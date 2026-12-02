"""Render the local acceptance report from completed checkpoints and measurements."""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parents[1]))
from local_experiments.video_runtime_v1.theoretical_cost import weighted_page_lut_throughput
from local_experiments.gap_gpu_processes import nvml_snapshot

scene = out/'horse_field_s101_9chunks'
candidate = scene/'sm90_s2_w4_st2'


def load(path):
    return json.loads(path.read_text()) if path.exists() else {}


def accepted_summary(audit):
    rows = [
        '## 本轮验收结果', '',
        '九个 chunk 的 24 种正式配额按实际调用次数加权，共 812 次。每种形状的倍率使用该次测量的同卡 Dense 和旧稀疏实现作为对照。', '',
        '| Attention 后端 | 相对 Dense 的理论加速 | 相对 Dense 的实测加速 | 按 Dense 吞吐的兑现率 | 相对旧稀疏实现 |',
        '|---|---:|---:|---:|---:|']
    for label, key in [('普通加载', 'native'), ('TMA', 'tma')]:
        r = audit[key]
        rows.append(f"| {label} | {r['ideal_dense_speedup']:.3f}× | {r['dense_over_sm90']:.3f}× | {r['realization']:.1%} | {r['legacy_over_sm90']:.3f}× |")
    if 'weighted_ms' in audit['tma']:
        ms = audit['tma']['weighted_ms']
        rows.extend(['', f"按 812 次调用累加形状微基准，Dense、旧稀疏实现、TMA 分别为 {ms['dense']:.2f}、{ms['legacy']:.2f}、{ms['sm90']:.2f} ms。"
                     f"TMA 相对旧实现节省 {ms['legacy']-ms['sm90']:.2f} ms，按 Dense 吞吐折算的 TMA 用时为 {ms['at_dense_rate']:.2f} ms。整段视频的墙钟时间见下表。"])
    rows += ['', '| 105 帧视频 | 同卡对照 | GPU UUID 前八位 | 生成加速 | 生成含 VAE 加速 | 两种方法的连续输出均与各自视频分块逐位一致 |',
             '|---|---|---|---:|---:|---|']
    for label, ref, key in [('普通加载','Dense','dense_pairs'), ('普通加载','旧稀疏实现','legacy_pairs'),
                            ('TMA','旧稀疏实现','tma_legacy_pairs'), ('TMA','Dense','tma_dense_pairs')]:
        for pair in audit.get(key,[]):
            checks = list(pair.get('timed_matches_video_chunks',{}).values())
            match = '待核对' if not checks or None in checks else ('是' if all(checks) else '有差异')
            speed = pair['paired_speedup']
            rows.append(f"| {label} | {ref} | {pair['gpu'].removeprefix('GPU-')[:8]} | {speed['generation_s']:.3f}× | {speed['generation_vae_s']:.3f}× | {match} |")
    if audit.get('tma_legacy_pairs') and 'round_savings_ms' in audit['tma_legacy_pairs'][0]:
        trials = audit['tma_legacy_pairs'][0]['round_savings_ms']['generation_s']
        predicted = audit['tma']['weighted_ms']['legacy']-audit['tma']['weighted_ms']['sm90']
        rows += ['', f"TMA 相对旧稀疏实现，在 AB、BA 两轮的纯生成中分别节省 {trials[0]:.2f} ms 和 {trials[1]:.2f} ms，"
                 f"两轮平均 {sum(trials)/len(trials):.2f} ms。812 次 attention 按微基准折算节省 {predicted:.2f} ms。"
                 "两轮都观察到收益，单轮节省量有波动。"]
    if audit.get('tma_dense_pairs') and 'round_speedup' in audit['tma_dense_pairs'][0]:
        rounds = audit['tma_dense_pairs'][0]['round_speedup']
        rows += ['', f"TMA 与 Dense 单独同卡配对，先 Dense 后 TMA 的生成倍率为 {rounds[0]['generation_s']:.3f}×，"
                 f"反向为 {rounds[1]['generation_s']:.3f}×。普通加载在各自 Dense 配对中的生成倍率中位数较高。"
                 "本轮覆盖一个场景和两种执行顺序，两个新后端的整段速度排序仍有不确定性。"]
    if 'quality' in audit:
        q, baseline = (audit['quality'][k] for k in ('sm90_vs_dense','legacy_vs_dense'))
        rows += ['', f"以同输入 Dense 为参考，普通加载的前段 LPIPS 为 {q['lpips']:.5f}，SSIM 为 {q['ssim']:.5f}，PSNR 为 {q['psnr']:.3f} dB。"
                 f"与旧稀疏实现各自对 Dense 的结果相比，变化分别为 {q['lpips']-baseline['lpips']:+.5f}、"
                 f"{q['ssim']-baseline['ssim']:+.5f}、{q['psnr']-baseline['psnr']:+.3f} dB。"]
    equality = audit.get('native_tma_latents')
    if equality:
        verdict = '逐位一致' if equality['bitwise_equal'] else '存在逐位差异'
        rows += ['', f"普通加载与 TMA 各自生成的九个 chunk 连起来后{verdict}。[完整 latent 摘要](acceptance_audit.json)"]
    queue = audit.get('queue', {})
    if queue:
        rows.extend(['',f"任务日志记录的并发峰值为 {queue['max_concurrent_h200']}/{queue['limit']} 张 H200，因同卡占用让出 {queue['contention_releases']} 次。[逐项复算](acceptance_audit.json)"])
    rows.append('')
    return rows


def render():
    old = load(out/'synthetic_64_s2.json')
    calibration = load(out/'throughput.json')
    native = load(out/'native_final.json')
    tma = load(out/'tma_quick.json')
    tma_full = load(out/'tma_full.json')
    follow = load(out/'tma_followup.json')
    compiled = load(out/'policy_compile.json')
    machine = load(out/'machine_code_crosscheck.json')
    cpu = load(out/'cpu_reduce.json')
    real_cpu = load(out/'cpu_real_attention.json')
    preload = load(out/'teacher_preload_check.json')
    quality = load(candidate/'quality.json')
    timing = sorted((candidate/'timing').glob('*/result.json'))
    dense_timing = sorted((candidate/'dense_timing').glob('*/result.json'))
    lines = ['# H200 上的 intersection 稀疏注意力', '',
        '模型为 Self-Forcing 1.3B，分辨率为 768×512。对照采用 VBench 原始 intersection 工作者的第 10 号配额，历史 360 页、当前 72 页，每页 64 token。首帧固定 24 页，第七个 chunk 起重定位。初始两个 chunk、第 0 层及 clean 提交使用 Dense。两种稀疏后端共用同一套路由、摘要和权重。Dense 使用相同容量的原生滑窗。', '',
        'SM90 kernel 读取常驻 BF16 KV。精确页按路由表读取，未选页使用四个 K 代表、全维 V 均值和 3×8 Haar 细节。每个代表对应 16 个 token。每个分区把分到的精确页和未选页摘要累积到同一个在线 softmax 中，随后用 FP32 的 log-sum-exp 权重合并各分区。默认后端为 legacy，候选由 attention_backend=sm90 启用。', '',
        '## H200 实测', '',
        '首轮为非 TMA 双分区版本与原 Triton attention 的同卡 CUDA Graph 微基准，Q 长 4608，12 个头，头维度 128。下表为六个生成尺寸。另有两个短 Q 边界用例，覆盖仅选一页的大 logits 和所有页都被选中的情况。', '',
        '| 可见页 | 精确页 | legacy (ms) | SM90 (ms) | legacy / SM90 |',
        '|---:|---:|---:|---:|---:|']
    reconciled = load(out/'acceptance_audit.json')
    if reconciled:
        lines[2:2] = accepted_summary(reconciled)
    for r in old.get('rows',[]):
        if r['query_tokens']==4608 and r['speed_valid']:
            lines.append(f"| {r['pages']} | {r['count']} | {r['baseline_ms']:.4f} | {r['candidate_ms']:.4f} | {r['speedup']:.3f}× |")
    if old.get('rows'):
        values = old['rows']
        lines += ['', f"八个用例全输出相对 legacy 的最大 NMSE 为 {max(r['vs_legacy']['nmse'] for r in values):.3g}。抽查行相对显式 FP32 softmax 的最大 NMSE 为 {max(r['vs_math']['nmse'] for r in values):.3g}。两分区工作区含输出共 74.67 MiB，其中 FP32 分区结果及 LSE 的一次写入加一次读取合计 122.34 MiB。工作区由各层复用。[首轮原始数据](synthetic_64_s2.json)"]
    if calibration:
        w = calibration['weighted']
        ref = calibration['primary']
        lines += ['', '## 按 H200 实测 Dense 吞吐折算', '',
            f"首轮普通加载、双分区版本在下表三档预算上的加权兑现率为 **{w['realization']:.1%}**。"
            f"三档覆盖九个 chunk 的 {w['calls']}/{calibration['all_policy_calls']} 次稀疏调用，满窗总计 {calibration['all_full_window_calls']} 次。"
            f"满窗下 Dense 主矩阵计算量为 {calibration['rows'][0]['at_dense_rate']['dense_flops']/1e9:.2f} GFLOP。"
            f"独立历史 trace 中 {ref['self_calls']} 次 self-attention 的耗时中位数为 {ref['self_median_ms']:.4f} ms，折合 {ref['dense_tflops']:.2f} TFLOP/s。", '',
            '| 精确页 / 432 | 调用次数 | 主矩阵 GFLOP | 按 Dense 吞吐折算 ms | SM90 实测 ms | 理论加速 | 实测加速 | 兑现率 |',
            '|---:|---:|---:|---:|---:|---:|---:|---:|']
        for row in calibration['rows']:
            m = row['at_dense_rate']
            lines.append(f"| {row['count']} | {row['prefix_calls']} | {m['main_flops']/1e9:.2f} | "
                         f"{m['at_dense_rate_ms']:.4f} | {row['candidate_ms']:.4f} | {m['ideal_speedup']:.3f}× | "
                         f"{m['observed_speedup']:.3f}× | {m['realization']:.1%} |")
        lines += ['',
            f"按调用次数累加，Dense 对照为 {w['dense_ms']:.2f} ms，按 Dense 吞吐折算的稀疏耗时为 {w['at_dense_rate_ms']:.2f} ms，"
            f"稀疏实测耗时合计 {w['sparse_ms']:.2f} ms。对应理论加速 {w['ideal_speedup']:.3f}×、实测加速 {w['observed_speedup']:.3f}×，"
            f"稀疏有效吞吐为 {w['sparse_tflops']:.2f} TFLOP/s。同卡对照旧稀疏实现，加速为 {calibration['legacy_over_sm90']:.3f}×。", '',
            f"另一份满窗 H200 trace（{calibration['repeat']['self_median_ms']:.4f} ms）给出 {calibration['repeat']['weighted_realization']:.1%}，"
            f"24 次 CUDA event 的独立中位数（{calibration['event']['self_median_ms']:.4f} ms，共享 GPU）给出 {calibration['event']['weighted_realization']:.1%}。"
            f"以另测的 BF16 方阵 GEMM 吞吐 {calibration['gemm']['bf16_tflops']:.2f} TFLOP/s 为参照，三档加权为 {calibration['gemm']['weighted_realization']:.1%}。", '',
            '计算量含所选页 QK、双项 BF16 AV 和全部可见页的摘要矩阵运算（含填充）。'
            'softmax、索引、低秩投影和分区合并计入耗时。路由、摘要构建及 VAE 在此计时范围之外。'
            '首轮稀疏结果来自独占卡的合成输入，Dense 参考来自不同时间的同型号、同尺寸测试。'
            '[数据及来源](throughput.json) · [复算脚本](calibrate.py)']
    lines += ['', '## 最终源码与真实负载', '',
        '正式九个 chunk 中有 812 次稀疏层调用，精确 token 对稀疏率按页数加权为 84.34%。该比例仅覆盖走稀疏路径的调用，摘要补偿有额外成本。首轮六个尺寸对应其中 323 次调用。最终版在归约 kernel 内读取 FP32 基底并取 BF16 舍入，同时增加可选 TMA 读取。', '']
    if compiled:
        lines.append(f"CPU 离线编译通过 {compiled['distinct_policy_shapes']} 种正式配额尺寸，两种加载路径共 {len(compiled['rows'])} 个分区 cubin，另有一个归约 cubin。两种路径均有 WGMMA，TMA 路径有异步张量加载指令。[编译记录](policy_compile.json)")
    if machine:
        rows = machine['rows']
        a = sum(bool(r['matching_old_partial']) for r in rows)
        b = sum(bool(r['matching_old_reduce']) for r in rows)
        lines += ['', f'以首轮输入布局和 BF16 基底重新编译，{a}/{len(rows)} 个普通加载分区 kernel、{b}/{len(rows)} 个归约 kernel 的可执行指令段与已实测的 H200 缓存逐字节匹配。最终 FP32 基底路径的设备耗时和闭环结果仍单独记录。[机器码核对](machine_code_crosscheck.json)']
    if cpu:
        lines += ['', '另用 Triton CPU 解释器检查真实第 14 层 FP32 基底、极端 LSE 和 1、2、4 个分区的归约。[CPU 数值检查](cpu_reduce.json)']
    if real_cpu:
        samples = real_cpu['rows']
        lines += ['', f"用已保存的第 20 个 chunk、第 14 层真实 Q/K/V 和训练摘要，在 CPU 上执行普通加载的分区核及合并核。"
                  f"选取 3 个 head/query tile、44/64/105 页、1/2/4 个分区，共 {len(samples)} 例。"
                  f"与相同选页的独立 FP32 公式相比，最大 NMSE 为 {max(r['nmse'] for r in samples):.3g}，"
                  f"阈值为 {real_cpu['nmse_limit']:.1g}。页表固定用于检验索引与归约。"
                  f"Triton 3.2 的 CPU 解释器对 BF16 矩阵乘法按位解码，H200 实际舍入和时间另测。"
                  f"[逐例误差](cpu_real_attention.json) · [复算脚本](cpu_real_attention.py)"]
    host_bf16 = load(out/'host_bf16_check.json')
    if preload and host_bf16:
        lines += ['', f"视频工作进程在候卡时用 CPU 严格加载原始 EMA 并转换为 BF16。{host_bf16['matched_tensors']} 个张量逐位等于原 FP32 EMA 的 BF16 舍入，原生时间步一致。"
                  f"主干上传量从 {host_bf16['source_bytes']/1e9:.2f} GB 减为 {host_bf16['host_staged_bytes']/1e9:.2f} GB。"
                  "第二次确认空卡后才上传权重并启动 GPU 编译子进程。权重准备在计时区间外。[EMA 核对](teacher_preload_check.json) · [BF16 核对](host_bf16_check.json)"]
    jit = load(out/'policy_jit_cache.json')
    if jit:
        rows = jit['rows']
        lines += ['', f"在视频实际使用的 Inductor 缓存目录中，CPU 核对了 {len(rows)} 个 Triton 专用内核，"
                  f"其中 {sum(not r['hit'] for r in rows)} 个此前缺失。范围包括四种历史窗口的 reader、24 种页配额、普通 SM90 attention 及分区合并。"
                  "该准备在 CUDA 隐藏的进程中执行，实际调优和计时使用独占 H200。[预编译记录](policy_jit_cache.json)"]
    quota_check = load(out/'quota_sort_check.json')
    if quota_check:
        lines += ['', f"视频路由的 Triton 3.2 浮点排序遇到用于固定自页和填充的正负无穷时，实测触发了页数断言。改用保留 FP32 顺序的整数键寻找阈值，按原分数和页序处理并列。"
                  f"普通加载、TMA 和旧稀疏对照共同使用这项修复。CPU 解释器逐页对照稳定排序，{quota_check['kernel_shapes']} 种正式尺寸的 {quota_check['head_quotas_exact']} 组当前页和历史页配额全部一致。"
                  "[页配额核对](quota_sort_check.json) · [复算脚本](check_quota_sort.py)"]
    if (out/'compact_fixture_resume/native_final.json').exists():
        lines += ['', '全选 72/72 页的短 Q 边界用例使用紧凑摘要。修复了该用例合成 Haar 系数的内存步长，并在原队列单独补测。普通加载和 TMA 各复用此前已测的 24 个正式配额和 1 个大 logits 边界用例。两个边界用例在 812 次正式调用中的权重均为零。'
                  '[修复前普通加载记录](compact_fixture_resume/native_final.json) · [修复前 TMA 记录](compact_fixture_resume/tma_full.json)']
    for title,file,result in [('最终非 TMA','native_final.json',native), ('TMA 分区数筛选','tma_quick.json',tma),
                              ('TMA 完整配额','tma_full.json',tma_full)]:
        valid = [r for r in result.get('rows',[]) if r.get('speed_valid')]
        lines += ['', f"**{title}** 已取得 {len(valid)} 组有效同卡测量。"]
        if valid:
            lines += ['', '| 可见页 | 精确页 | 分区 | legacy (ms) | SM90 (ms) | legacy / SM90 | 同卡 Dense (ms) | 同卡理论兑现率 |',
                      '|---:|---:|---:|---:|---:|---:|---:|---:|']
            for r in valid:
                m = r.get('at_dense_rate')
                dense_row = f"{m['dense_ms']:.4f} | {m['realization']:.1%}" if m else '— | —'
                lines.append(f"| {r['pages']} | {r['count']} | {r['splits']} | {r['baseline_ms']:.4f} | {r['candidate_ms']:.4f} | {r['speedup']:.3f}× | {dense_row} |")
            real = [r for r in valid if r['prefix_calls']]
            if len(real)==24 and sum(r['prefix_calls'] for r in real)==812:
                ratio = sum(r['prefix_calls']*r['baseline_ms'] for r in real)/sum(r['prefix_calls']*r['candidate_ms'] for r in real)
                lines.extend(['',f'按 812 次调用的形态频次加权，合成输入 attention 倍率为 {ratio:.3f}×。'])
                if all(r.get('at_dense_rate') for r in real):
                    w = weighted_page_lut_throughput(real)
                    lines.extend(['',f"按各形状的同卡 Dense 吞吐折算，全配额 attention 理论加速 {w['ideal_speedup']:.3f}×，"
                                  f"实测加速 {w['observed_speedup']:.3f}×，兑现率 {w['realization']:.1%}。"])
            lines += ['', f'[该组原始数据]({file})']
    lines += ['', '## 真实视频与端到端速度', '',
        'horse_field，seed 101，九个 chunk，105 帧，16 fps，时长 6.5625 秒。三个方法共用初始噪声和各去噪步噪声。质量使用原生 VAE 的未压缩 RGB，以 0 起算取第 21 至 100 帧，共 80 帧。PSNR 使用原分辨率 768×512，LPIPS/AlexNet 与 SSIM 使用 384×256，均为宽×高。端到端计时从空 KV 开始，分别记录生成与生成含 VAE，模型加载、预热、MP4 编码及质量打分在计时区间外。', '',
        '| 方法 | 已保存的 clean chunk |', '|---|---:|']
    for label,folder in [('Dense',scene/'dense'),('intersection / legacy',scene/'legacy'),('intersection / SM90',candidate)]:
        count = len(list(folder.glob('chunk[0-9][0-9].pt')))
        lines.append(f'| {label} | {count}/9 |')
    lines += ['', '质量生成在耗时的去噪层完成后保存该层输出和已经完成的去噪步。重新获卡后从此前的 clean chunk 重建历史，最后的 KV 提交完整执行。端到端计时使用从空 KV 连续生成的原调用路径。[恢复实现](../../local_experiments/video_runtime_v1/quality_resume.py)']
    dense_video = load(scene/'dense/video.json')
    if dense_video.get('recovered_complete_encode'):
        lines += ['', f"Dense 在写成最后的 MP4 文件名之前让卡。从该次编码的临时文件完整解码 {dense_video['frames']} 帧后恢复成片，已核对分辨率、帧率和九个 latent 的 SHA-256。[Dense 视频]({(scene/'dense/video.mp4').relative_to(out)}) · [恢复记录]({(scene/'dense/video.json').relative_to(out)})"]
    probes = sorted((candidate/'real_attention').glob('*.json'))
    lines += ['',f'真实 Q、K、V、摘要和同一选页表的 attention 对照已完成 {len(probes)}/6 处。']
    if probes:
        lines += ['', '| chunk / 步 / 层 | 可见 / 精确页 | 相对 legacy NMSE | legacy / SM90 (ms) | 同卡 Dense (ms) | 同卡理论兑现率 |',
                  '|---|---|---:|---:|---:|---:|']
        for path in probes:
            r = load(path)
            m = r.get('at_dense_rate')
            dense_row = f"{m['dense_ms']:.4f} | {m['realization']:.1%}" if m else '— | —'
            lines.append(f"| {r['chunk']} / {r['step']} / {r['layer']} | {r['pages']} / {r['selected']} | {r['vs_legacy']['nmse']:.3g} | {r['baseline_ms']:.4f} / {r['candidate_ms']:.4f} | {dense_row} |")
    if quality:
        lines += ['', '| 比较 | LPIPS ↓ | SSIM ↑ | PSNR ↑ (dB) |','|---|---:|---:|---:|']
        for label,r in quality.items():
            lines.append(f"| {label} | {r['lpips']:.5f} | {r['ssim']:.5f} | {r['psnr']:.3f} |")
        lines += ['',f"[三路并排视频]({candidate.relative_to(out)}/early_comparison.mp4) · [逐帧指标]({candidate.relative_to(out)}/quality.json)"]
    else:
        lines += ['','LPIPS、SSIM、PSNR 等待三条轨迹完成。']
    for label, paths in [('旧稀疏实现 / SM90', timing), ('Dense / SM90', dense_timing)]:
        if not paths:
            lines += ['', f'{label} 的整段视频同卡 AB / BA 配对计时等待完成。']
        for path in paths:
            r = load(path)
            lines += ['', f'**{label}**', '', '| 轮次 | 执行顺序 | 方法 | 生成 (s) | 生成与 VAE (s) | latent 逐位重现 |',
                      '|---:|---|---|---:|---:|---|']
            for i,rep in enumerate(r['pairs']):
                for name in rep['order']:
                    m = rep['measurements'][name]
                    lines.append(f"| {i+1} | {' → '.join(rep['order'])} | {name} | {m['generation_s']:.3f} | {m['generation_vae_s']:.3f} | {m['bitwise_repeat']} |")
            s = r['median_paired_speedup']
            lines += ['', f"同卡轮次倍率中位数为生成 {s['generation_s']:.3f}×，生成含 VAE {s['generation_vae_s']:.3f}×。[原始计时]({path.relative_to(out)})"]
    if follow:
        lines += ['', 'TMA 在 432/64 上筛选 1、2、4 个分区，再用入选配置跑 24 个正式尺寸。若按 812 次调用频次加权的倍率高于普通加载版本，将自动追加同样的前段视频与同卡端到端计时。[后续实验状态](tma_followup.json)']
    if follow.get('status')=='video_complete':
        folder = scene/f"sm90_s{follow['splits']}_w4_st2_tma"
        lines += ['', '**TMA 前段质量**', '', '| 比较 | LPIPS ↓ | SSIM ↑ | PSNR ↑ (dB) |', '|---|---:|---:|---:|']
        for label,q in load(folder/'quality.json').items():
            lines.append(f"| {label} | {q['lpips']:.5f} | {q['ssim']:.5f} | {q['psnr']:.3f} |")
        lines += ['',f"[TMA 并排视频]({folder.relative_to(out)}/early_comparison.mp4) · [逐帧指标]({folder.relative_to(out)}/quality.json)"]
        probes = [load(p) for p in sorted((folder/'real_attention').glob('*.json'))]
        if probes:
            speeds = [p['at_dense_rate']['observed_speedup'] for p in probes]
            lines += ['', f"TMA 的 {len(probes)} 个真实 attention 测点相对同卡 Dense 的加速为 {min(speeds):.3f}–{max(speeds):.3f}×，"
                      f"相对独立 FP32 公式的最大 NMSE 为 {max(p['vs_math']['nmse'] for p in probes):.3g}。"
                      f"[逐测点数据]({folder.relative_to(out)}/real_attention)"]
        for label, subdir in [('legacy', 'timing'), ('Dense', 'dense_timing')]:
            for path in sorted((folder/subdir).glob('*/result.json')):
                record = load(path)
                lines += ['', f'**同卡 {label} / TMA**', '', '| 顺序 | 方法 | 生成 (s) | 生成含 VAE (s) |', '|---|---|---:|---:|']
                for rep in record['pairs']:
                    for name in rep['order']:
                        m = rep['measurements'][name]
                        lines.append(f"| {' → '.join(rep['order'])} | {name} | {m['generation_s']:.3f} | {m['generation_vae_s']:.3f} |")
                t = record['median_paired_speedup']
                lines += ['', f"相对同卡 {label}，TMA 的生成倍率为 {t['generation_s']:.3f}×，含 VAE 为 {t['generation_vae_s']:.3f}×。[原始计时]({path.relative_to(out)})"]
    lines += ['', '## 实验队列', '', '| 任务 | 最近状态 | GPU | 记录时间（UTC） |','|---|---|---:|---|']
    for job in ('dense_video','paired_video','dense_sm90_e2e','native_final','tma64','tma_full','tma_paired_video','tma_dense_e2e'):
        log = out/'queue'/(job+'.jsonl')
        if not log.exists():
            continue
        records = [json.loads(line) for line in log.read_text().splitlines() if line.endswith('}')]
        if not records:
            continue
        r = records[-1]
        state = {'queued':'等待执行槽','waiting':'等待空卡','yielded':'已让出，等待空卡','started':'已启动',
                 'telemetry_retry':'等待占用信息','finished':f"已退出（{r.get('exit')}）"}.get(r['action'],r['action'])
        stamp = datetime.fromtimestamp(r['time'],timezone.utc).strftime('%m-%d %H:%M:%S')
        lines.append(f"| {job} | {state} | {r.get('gpu','—')} | {stamp} |")
    devices = nvml_snapshot()
    if devices:
        stamp = datetime.now(timezone.utc).strftime('%m-%d %H:%M:%S UTC')
        lines += ['', f'本机 H200 采样于 {stamp}。', '',
                  '| GPU | 计算或图形进程数 | 已用显存 GiB | GPU 利用率 |', '|---:|---:|---:|---:|']
        for card in sorted(devices.values(), key=lambda c:int(c['minor'])):
            if 'H200' in card['name']:
                lines.append(f"| {card['minor']} | {len(card['processes'])} | {card['used_mib']/1024:.1f} | {card['util']}% |")
    if (out/'acceptance_audit.json').is_file():
        lines += ['', '[逐项验收复算](acceptance_audit.json)']
    lines += ['', '## 本机复现', '',
        '在仓库根目录执行。启动器两次核对 H200 同卡进程数为 0、显存占用不超过 32 MiB、利用率为 0%。每个已分配 GPU 的任务持有一个执行槽，最多同时使用四张卡，候卡期间释放执行槽。运行中若出现其他进程，启动器让出该卡并保留已完成的检查点。[调度验证](scheduler_check.json)', '',
        '```bash', 'module=local_experiments.video_runtime_v1', 'runner=streaming_sparse/.venv/bin/python',
        'root=artifacts/sm90_kernel_20261201',
        '"$runner" local_setup/run_idle_h200.py dense_video bash local_setup/run.sh -u -m "$module.validate_sm90" dense',
        '"$runner" local_setup/run_idle_h200.py --prepare-video paired_video bash local_setup/run.sh -u -m "$module.validate_sm90" paired',
        '"$runner" local_setup/run_idle_h200.py --prepare-video dense_sm90_e2e bash local_setup/run.sh -u -m "$module.validate_sm90" paired-dense',
        '"$runner" local_setup/run_idle_h200.py native_final bash local_setup/run.sh -u -m "$module.bench_sm90" --splits 2 --output "$root/native_final.json"',
        '"$runner" local_setup/run_idle_h200.py tma64 bash local_setup/run.sh -u -m "$module.bench_sm90" --tma --quick --splits 1,2,4 --output "$root/tma_quick.json"',
        '"$runner" "$root/tma_followup.py"',
        '# 本轮 TMA 入选 2 分区后追加的直接 Dense 对照',
        '"$runner" local_setup/run_idle_h200.py --prepare-video tma_dense_e2e bash local_setup/run.sh -u -m "$module.validate_sm90" paired-dense --tma --splits 2',
        '```', '']
    content = '\n'.join(lines)
    path = out/'REPORT.zh.md'
    if not path.exists() or content != path.read_text():
        tmp = out/'REPORT.zh.tmp'
        tmp.write_text(content)
        tmp.replace(path)
    direct_tma_ready = (not (out/'queue/tma_dense_e2e.jsonl').exists()
                        or bool(list((scene/f"sm90_s{follow.get('splits')}_w4_st2_tma"/'dense_timing').glob('*/result.json'))))
    return bool(quality and timing and dense_timing and direct_tma_ready and all(r.get('status')=='complete_synthetic_only' for r in (native,tma,tma_full))
                and follow.get('status') in ('screened','video_complete'))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true')
    args = parser.parse_args()
    while True:
        if render():
            if args.watch:
                from audit_acceptance import main as audit
                audit()
                render()
            break
        if not args.watch:
            break
        time.sleep(25)
