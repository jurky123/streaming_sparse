"""Dominant-FLOP envelope, not a hardware latency prediction. No GPU required."""
import json
from pathlib import Path

H,Q,D,PAGE,R,RANK = 12,4608,128,64,4,8
WIDTH,FFN,TEXT = 1536,8960,512

def attention(p):
    return 4*H*Q*(p*PAGE)*D


def page_lut_throughput(pages, selected, dense_ms, sparse_ms, *,
                        query_tokens=Q, heads=H, head_dim=D, exact_block=64):
    """Main QK/AV matrix work for the SM90 page LUT, calibrated to dense SDPA.

    The duration includes the partition merge. The matrix ledger omits the
    final rank projection, softmax, indexing, scalar reductions and traffic.
    """
    if not 0 < selected <= pages or min(dense_ms, sparse_ms, query_tokens, heads) <= 0:
        raise ValueError('Positive paired times and a valid page budget are required')
    if head_dim != 128 or exact_block not in (64, 128):
        raise ValueError('Expected the SM90 D128, Page64 kernel')
    queries = query_tokens * heads
    exact_tokens = (selected * PAGE + exact_block - 1) // exact_block * exact_block
    scanned_pages = (pages + 15) // 16 * 16
    dense = 4 * queries * pages * PAGE * head_dim
    exact = 6 * queries * exact_tokens * head_dim  # one QK and two probability–V products
    # Four K reps, two full-mean AV products, and three two-term AVs padded from rank 8 to 16.
    summary = 2 * queries * scanned_pages * (R * head_dim + 2 * head_dim + 2 * (R - 1) * 16)
    work = exact + summary
    at_dense_rate = dense_ms * work / dense
    return dict(exact_flops=exact, summary_flops=summary, main_flops=work, dense_flops=dense,
                dense_ms=dense_ms, dense_tflops=dense / (dense_ms * 1e9),
                sparse_tflops=work / (sparse_ms * 1e9), at_dense_rate_ms=at_dense_rate,
                ideal_speedup=dense / work, observed_speedup=dense_ms / sparse_ms,
                realization=at_dense_rate / sparse_ms)


def weighted_page_lut_throughput(rows):
    """Roll up one backend/configuration using each shape's own dense reference."""
    calls = sum(r['prefix_calls'] for r in rows)
    if not calls:
        raise ValueError('The rollup requires measured deployment calls')
    dense_ms = sum(r['prefix_calls'] * r['at_dense_rate']['dense_ms'] for r in rows)
    predicted_ms = sum(r['prefix_calls'] * r['at_dense_rate']['at_dense_rate_ms'] for r in rows)
    sparse_ms = sum(r['prefix_calls'] * r['candidate_ms'] for r in rows)
    flops = sum(r['prefix_calls'] * r['at_dense_rate']['main_flops'] for r in rows)
    return dict(calls=calls, dense_ms=dense_ms, at_dense_rate_ms=predicted_ms, sparse_ms=sparse_ms,
                sparse_tflops=flops / (sparse_ms * 1e9), ideal_speedup=dense_ms / predicted_ms,
                observed_speedup=dense_ms / sparse_ms, realization=predicted_ms / sparse_ms)

def sparse_main(p):
    return dict(exact=attention(int(p*.1)),
                representative_qk=2*H*Q*p*R*D,
                full_mean=2*H*Q*p*D,
                detail_weight=2*H*Q*p*R*(R-1),
                detail_av=2*H*Q*p*(R-1)*RANK,
                detail_reconstruction=2*H*Q*RANK*D)

# Self Q/K/V/O, two FFN linears, cross Q/O and cross QK/AV.
# Cached cross K/V projections, normalization, modulation, nonlinearities,
# sparse summary/grouping/encoding, memory traffic and launches are omitted.
common = 8*Q*WIDTH**2 + 4*Q*WIDTH*FFN + 4*Q*WIDTH**2 + 4*Q*TEXT*WIDTH

def generation(chunks,route_g):
    dense=sparse=0
    for chunk in range(chunks):
        p=min(chunk+1,6)*72
        d=attention(p)
        s=sum(sparse_main(p).values())+route_g*1e9
        dense+=5*30*(common+d)
        # First two chunks, layer 0 and each clean commit remain Dense.
        sparse+=5*30*(common+d) if chunk<2 else 5*30*common+34*d+116*s
    return dense/sparse

def run():
    p=432;parts=sparse_main(p);d=attention(p)
    result=dict(assumptions='Dominant FLOPs, FMA=2. Equal effective throughput across precisions assumed. Extra routing modeled as 4-5 GFLOP/layer, a planning estimate, not an exact operation census. Omitted summary/commit and memory costs make estimates optimistic.',
                saturated_pages=p,dense_attention_gflop=d/1e9,
                sparse_main_gflop={k:v/1e9 for k,v in parts.items()},
                main_attention_speedup=d/sum(parts.values()),
                attention_with_route_speedup=[d/(sum(parts.values())+g*1e9) for g in (5,4)],
                unchanged_per_layer_gflop=common/1e9,
                generation_dominant_flop_speedup={str(n):[generation(n,g) for g in (5,4)] for n in (9,21)})
    path=Path('artifacts/video_runtime_v1/formal_short_15/theoretical_cost.json')
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':run()
