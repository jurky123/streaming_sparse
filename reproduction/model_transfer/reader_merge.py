"""Merge compact Reader shards with the reference FP64 reduction order on SM80."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _merge(STATE, LOGS, H, ERROR, LOGZ, N: tl.constexpr, S: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    component = tl.arange(0, 2)
    d = tl.arange(0, 16)
    base = row[:, None] * S * 2 + component[None, :]
    valid = row[:, None] < N
    peak = tl.full((ROWS, 2), -float('inf'), tl.float64)
    has_nan = tl.full((ROWS, 2), False, tl.int1)
    for shard in tl.static_range(S):
        z = tl.load(LOGS + base + 2 * shard, valid, 0.).to(tl.float64)
        peak = tl.maximum(peak, z)
        has_nan = has_nan | (z != z)

    # Spatial softmax accumulates the short, strided dimension in order.
    exponentials = ()
    den = tl.full((ROWS, 2), 0., tl.float64)
    for shard in tl.static_range(S):
        z = tl.load(LOGS + base + 2 * shard, valid, 0.).to(tl.float64)
        value = libdevice.exp(z - peak)
        exponentials += (value,)
        den += value

    # logsumexp uses a contiguous reduction with adjacent-lane shuffle sums.
    WIDTH: tl.constexpr = triton.next_power_of_2(S + 1) // 2
    lanes = ()
    for lane in tl.static_range(WIDTH):
        if lane + WIDTH < S:
            lanes += (exponentials[lane] + exponentials[lane + WIDTH],)
        else:
            lanes += (exponentials[lane],)
    for level in tl.static_range(WIDTH.bit_length() - 1):
        merged = ()
        for lane in tl.static_range(WIDTH >> (level + 1)):
            merged += (lanes[2 * lane] + lanes[2 * lane + 1],)
        lanes = merged
    logmass = tl.where(tl.abs(peak) == float('inf'), peak, libdevice.log(lanes[0]) + peak)
    selected_logz, _ = tl.split(tl.where(has_nan, float('nan'), logmass))
    tl.store(LOGZ + row, selected_logz, row < N)

    # torch.sum over the strided state dimension uses four accumulators.
    result = tl.full((ROWS, 2, 16), 0., tl.float64)
    for accumulator in tl.static_range(4):
        partial = tl.full((ROWS, 2, 16), 0., tl.float64)
        for group in tl.static_range(triton.cdiv(S, 4)):
            shard_index = 4 * group + accumulator
            if shard_index < S:
                z = tl.load(LOGS + base + 2 * shard_index, valid, 0.).to(tl.float64)
                weight = libdevice.div_rn(libdevice.exp(z - peak), den)
                offset = (base[:, :, None] + 2 * shard_index) * 16 + d[None, None, :]
                state = tl.load(STATE + offset, row[:, None, None] < N, 0.).to(tl.float64)
                partial += weight[:, :, None] * state
        result += partial
    selected, target = tl.split(tl.permute(result, (0, 2, 1)))
    offset = row[:, None] * 16 + d[None, :]
    tl.store(H + offset, selected, valid)
    tl.store(ERROR + offset, target - selected, valid)


def merge(state, logs):
    batch, probes, shards = state.shape[:3]
    output = torch.empty((batch, probes, 16), device=state.device, dtype=torch.float64)
    error = torch.empty_like(output)
    logz = output.new_empty((batch, probes))
    _merge[(triton.cdiv(batch * probes, 16),)](
        state, logs, output, error, logz, batch * probes, shards, 16,
        num_warps=4, enable_fp_fusion=False)
    return output, error, logz
