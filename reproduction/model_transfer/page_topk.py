"""Stable Page64 rankings for initial Risk quotas and Reader swap candidates."""
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _rank(value, page, valid, BLOCK: tl.constexpr, KEEP: tl.constexpr, SMALLEST: tl.constexpr):
    # High word orders FP32, low bits prefer the earliest page on a tie.
    bits = value.to(tl.uint32, bitcast=True)
    bits = tl.where(value == 0, 0, bits)
    ordered = tl.where(bits >> 31 != 0, ~bits, bits ^ 0x80000000)
    ordered = tl.where(value != value, 0xffffffff, ordered)
    if SMALLEST:
        ordered = ~ordered
    key = ordered.to(tl.uint64) * BLOCK + (BLOCK - 1 - page).to(tl.uint64)
    best = tl.topk(tl.where(valid, key + 1, 0), KEEP)
    return BLOCK - 1 - ((best - 1) % BLOCK).to(tl.int32)


@triton.jit
def _initial(RISK, IDS, T: tl.constexpr, P: tl.constexpr, ANCHOR: tl.constexpr,
             HIST: tl.constexpr, NH: tl.constexpr, NC: tl.constexpr,
             BH: tl.constexpr, BC: tl.constexpr, KH: tl.constexpr, KC: tl.constexpr,
             BA: tl.constexpr):
    row = tl.program_id(0)
    src = RISK + row * P
    dst = IDS + row * (ANCHOR + NH + NC)
    anchor = tl.arange(0, BA)
    tl.store(dst + anchor, anchor, anchor < ANCHOR)
    if NH:
        page = tl.arange(0, BH)
        risk = tl.load(src + ANCHOR + page, page < HIST, 0.)
        best = _rank(risk, page, page < HIST, BH, KH, False)
        out = tl.arange(0, KH)
        tl.store(dst + ANCHOR + out, best + ANCHOR, out < NH)
    page = tl.arange(0, BC)
    risk = tl.load(src + ANCHOR + HIST + page, page < T, 0.)
    risk = tl.where(page == row % T, float('inf'), risk)
    best = _rank(risk, page, page < T, BC, KC, False)
    out = tl.arange(0, KC)
    tl.store(dst + ANCHOR + NH + out, best + ANCHOR + HIST, out < NC)


def initial(risk, anchor, history, tiles, nh, nc):
    heads = risk.size(0)
    result = torch.empty((heads, tiles, anchor + nh + nc), device=risk.device, dtype=torch.long)
    if (os.getenv("TRANSFER_WARP_RANK") == "1" and risk.is_contiguous()
            and risk.dtype == torch.float32 and max(anchor, nh, nc) <= 32
            and ((tiles == 110 and history <= 320) or (tiles == 74 and history <= 448))):
        from hot_sm80 import launch
        launch("ranked", (risk, result), heads * tiles, anchor, history, tiles, nh, nc)
        return result
    power = triton.next_power_of_2
    _initial[(heads * tiles,)](risk, result, tiles, risk.size(-1), anchor, history, nh, nc,
                              power(max(1, history)), power(tiles), power(max(1, nh)),
                              power(nc), power(max(1, anchor)), num_warps=4)
    return result


@triton.jit
def _pool(RISK, MASK, REMOVE, ADD, T: tl.constexpr, RS0: tl.constexpr, RS1: tl.constexpr,
          MS0: tl.constexpr, MS1: tl.constexpr, START: tl.constexpr, WIDTH: tl.constexpr,
          NR: tl.constexpr, NA: tl.constexpr, BLOCK: tl.constexpr, KR: tl.constexpr,
          KA: tl.constexpr, OWN: tl.constexpr, TILE0: tl.constexpr):
    row = tl.program_id(0)
    h = row // T
    tile = row % T
    page = tl.arange(0, BLOCK)
    valid = page < WIDTH
    score = tl.load(RISK + h * RS0 + tile * RS1 + START + page, valid, 0.)
    selected = tl.load(MASK + h * MS0 + tile * MS1 + START + page, valid, 0)
    eligible = selected
    if OWN:
        eligible = eligible & (page != tile + TILE0)
    r = _rank(tl.where(eligible, score, float('inf')), page, valid, BLOCK, KR, True)
    a = _rank(tl.where(selected, -float('inf'), score), page, valid, BLOCK, KA, False)
    ir, ia = tl.arange(0, KR), tl.arange(0, KA)
    tl.store(REMOVE + row * NR + ir, r + START, ir < NR)
    tl.store(ADD + row * NA + ia, a + START, ia < NA)


def pool(risk, mask, start, width, nr, na, own, first_tile):
    heads, tiles = risk.shape[:2]
    remove = torch.empty((heads, tiles, nr), device=risk.device, dtype=torch.long)
    add = remove.new_empty((heads, tiles, na))
    if (os.getenv("TRANSFER_WARP_RANK") == "1" and risk.dtype == torch.float32
            and risk.stride(2) == mask.stride(2) == 1 and width <= 448 and max(nr, na) <= 32):
        from hot_sm80 import launch
        launch("ranked_pool", (risk, mask, remove, add), heads * tiles, tiles,
               *risk.stride()[:2], *mask.stride()[:2], start, width, nr, na,
               first_tile if own else -1)
        return remove, add
    power = triton.next_power_of_2
    _pool[(heads * tiles,)](risk, mask, remove, add, tiles, *risk.stride()[:2],
                            *mask.stride()[:2], start, width, nr, na, power(width),
                            power(nr), power(na), own, first_tile, num_warps=4)
    return remove, add
