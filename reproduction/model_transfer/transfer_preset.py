"""A100 inference defaults. Keep historical stages available for replay."""

import os

# Each named experiment includes all earlier implementation switches.
HOT_STAGES = {
    "new": (
        "POOL_PROJECTED",
        "TAIL8",
        "RISK_LAYOUT",
        "DIRECT_LOGITS",
        "FALLBACK_COEFF",
    ),
    "optimized": (
        "RISK_INPUT",
        "READER_FEATURES",
        "WARP_READER",
        "NATIVE_KV",
        "TAIL_STATS",
        "LATE_V",
    ),
    "tuned": ("RISK_COLS", "PAIR_GAINS", "PRECISE_READER"),
    "fast": ("RISK_NORM", "QUERY_GRID", "JOINT_READER"),
    "fused": ("PROBE_MM", "PAGE_ENCODING"),
    "warp": ("WARP_FOLD", "WARP_GAINS", "PAGE_FEATURES"),
    "compact": ("SHORT_TAIL", "SPLIT_RETRY"),
    "direct": ("DIRECT_SUMMARY", "RETRY_TWO"),
    "aligned": ("ALIGNED8", "HISTORY_TAIL", "DEFER_RETRY"),
    "joint": ("JOINT_RISK",),
    "native": ("NATIVE_5B",),
    "tiled": (
        "NATIVE_ALL",
        "QUERY_COPY",
        "INLINE_TAIL",
        "STAGE_TAIL",
        "TILED_READER",
        "CURRENT_VALUES",
    ),
    "stream": ("SHORT_RETRY",),
    "fold": ("PAIRED_GAINS", "LOCAL_RISK"),
    "vector": ("VECTOR_PROBES", "VECTOR_FEATURES"),
    "narrow": ("NARROW_STATES",),
    "ranked": ("WARP_RANK", "STATE_DIV"),
    "split_risk": ("SPLIT_RISK",),
    "planes": ("PLANES_14B",),
    "grouped": ("GROUP_POLICY",),
    "online": ("ONLINE_RETRY",),
}


def sxm_switches(five):
    """A100 backbone selected by the paired SXM4 tests."""
    if five:
        return dict(TRANSFER_ROTATED_K5="1", TRANSFER_PANEL5="1")
    return dict(TRANSFER_SQUARE="1")


def attention_updates(five):
    flags = {"TRANSFER_POOL_BY_HEAD": "1"}
    if not five:
        flags["TRANSFER_RISK_TAIL6"] = "1"
    return flags


def default_switches(five):
    keys = """
        MULTIHEAD CACHE_PACKED FUSED_RISK BATCH_READER_POLICY GRAPH_READER
        GRAPH_TAIL COMPACT_STATES INLINE_MASS PAIRED_FALLBACK REUSE_HISTORY
        PAGE_TOPK MERGE_SHARDS READER_COEFF COMPACT_POLICY POLICY_FEATURES
        RISK_PROBES BACKBONE_RMS BACKBONE_ROPE READER_VALUES ROW_RMS BLOCK_NORM
    """.split()
    keys.extend(("STREAM_KV5", "TEXT_KV5") if five else ("STREAM_KV14", "DIRECT_QKV14"))
    for stage, flags in HOT_STAGES.items():
        keys.extend(flags)
        if stage == "online":
            break
    if five:
        keys.append("ADD_NORM5")
    return {"TRANSFER_" + k: "1" for k in keys} | sxm_switches(five) | attention_updates(five)


def install_default(five):
    import torch

    if "A100" not in torch.cuda.get_device_name():
        return False
    for key, value in default_switches(five).items():
        os.environ.setdefault(key, value)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    return True
