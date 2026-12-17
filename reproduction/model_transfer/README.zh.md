# LongLive 2.0 5B 与 CausVid-Plus 14B 迁移实验

[实验目录与本机数据](FILES.zh.md) · [长片配对与逐窗耗时](vbench_pilot/hot_pcie/reports/RANKED_VIDEO.zh.md) · [Reader 乘加融合归档](vbench_pilot/hot_pcie/archive/reader_fma/RESULTS.zh.md)

**5B 和 14B 的 A100 默认稀疏实现为 [sxm_v2](vbench_pilot/hot_next/native_light/followup/RESULTS.zh.md)**。在[与原生主干 LightForcing 对照的 sxm 版本](vbench_pilot/hot_next/native_light/RESULTS.zh.md)上，两者都更新了摘要池化，5B 融合了交叉注意力后的残差加法与 adaLN，14B 优化了满窗 Risk 的六个尾页。[默认开关](transfer_preset.py)在构建模型之前生效。LongLive 额外使用 4.83 GiB 缓存旋转后的 K。CausVid-Plus 只对六个方阵应用特定的 cuBLASLt 配置。两模型均沿用已标定的算法与权重。

- 单条推理用 `teacher.py --modules … --policy …`，VBench 用 `run.sh 模型 时长 --methods ours`。两者在 A100 上自动选择默认实现，加 `--legacy` 可按原环境复跑。显式环境开关优先。Dense 教师采集和换页标定保留原路径。
- 长片测速用 `run.sh --benchmark-long 模型 输出目录 --hot default`，上一版用 `--hot sxm`，两者分别保存结果。历史四方法及各阶段对照保留原命令，单独测原生主干 LightForcing 时用 `--hot lightforcing --native-light`。
- 计时和逐项核对来自 A100 SXM4 80GB。其他 A100 的吞吐随显卡和功耗条件变化，非 A100 继续沿用原始入口。

早期 A100 PCIe 实验见[共享主干和同卡长片](vbench_pilot/hot_pcie/RESULTS.zh.md)、[稀疏实现逐窗归因](vbench_pilot/hot_pcie/reports/SPARSE.zh.md)和[复现命令](vbench_pilot/hot_pcie/PROTOCOL.zh.md)。前一轮为[稀疏热点续测](vbench_pilot/hot_next/RESULTS.zh.md)。历史结果见[同卡 30 秒四方法对照](vbench_pilot/long_dec12/RESULTS.zh.md)和[前四轮优化](vbench_pilot/hot_dec12/RESULTS.zh.md)。

以 803e400 的自然 Page64 配置 A 为起点。LongLive 使用 NVlabs/LongLive 的 LongLive2.0（7c662b8），CausVid-Plus 使用 GoatWu/CausVid-Plus（b3e1ff9）和 lightx2v 发布的九步因果蒸馏权重。两套模型各自拟合稀疏模块。

| 参数 | LongLive 2.0 | CausVid-Plus |
|---|---:|---:|
| Transformer 层数／头数 | 30／24 | 40／40 |
| 每帧 token／每块 latent 帧数 | 880／8 | 1560／3 |
| 去噪步数 | 4 | 9 |
| 窗口 latent 帧数 | 32 | 21 |

首帧、其他历史、当前块独立分页，部分页使用有效 token 数参与归一化。历史 clean 块保留页边界。前两块及第 0 层走原生 dense，clean 禁用集合纠偏。以原配置的非锚点 10% 为计算上限，使用 5%、7.5%、10% 三档统一总预算，联合重选当前／历史份额。

### 下载已标定的稀疏模块权重

Krea Realtime Video 14B 使用独立的[权重和逐步配置](weights/krea/README.md)。通过 [krea_checkpoint.py](krea_checkpoint.py) 加载已评分策略。详见[补训与 VBench 排名](KREA_REFINE.zh.md)。

从仓库根目录运行推理时，按下表给 `teacher.py` 传入 `--modules` 和 `--policy`（表内路径相对于 `reproduction/model_transfer/`）。这两组权重对应 12 月 7 日最终消融，包含逐层摘要、补偿、Risk、输出投影和模型共享的 AdaptivePhi、LocalReader。第 0 层使用 Dense。

| 模型 | `--modules` | `--policy` |
|---|---|---|
| LongLive 2.0 5B | [weights/longlive/modules](weights/longlive/modules) | [七层最终策略](correction_joint85/longlive/validated_candidate.json) |
| CausVid-Plus 14B | [weights/causvid/modules](weights/causvid/modules) | [九层最终策略](correction_joint85/causvid/policy.json) |

各模型的 `weights/<模型名>/quota.json` 保存预算标定结果。在 `reproduction/model_transfer/weights/` 下运行 `sha256sum -c SHA256SUMS` 可校验全部 70 个权重文件和两份预算文件。完整推理另需上游生成器权重；固定输入内核回放另需文末所述的真实 Q/K/V。

### 从头标定

用 collect_training.sh 启动单模型流程，位置参数依次为模型名（longlive 或 causvid）、上游源码绝对路径（LongLive 传 LongLive2.0 子目录）、生成器权重绝对路径、结果目录绝对路径。通过 CUDA_VISIBLE_DEVICES 指定单卡。闭环 LPIPS 筛选需要放到上游预期路径的对应 VAE。UMT5 文本条件直接读取仓库实验使用的 embedding。

1. 用 forest_run 和 kitchen_cook，各取 seed 113、557，采集 Dense 的真实 Q/K/V、输出和各步预测 latent。每个采样单元保留一个 Q64 tile 及其完整 KV 窗口。长片滚窗后也采集一块。
2. 按模型、层、头重新拟合投影基底、R4 摘要、补偿和 Risk，并在目标训练记录上训练 AdaptivePhi 和 LocalReader。
3. 在单独的 seed 231、331 上交叉比较三档总预算和十档当前份额，以同输入 Dense 的视频 LPIPS 排序。固定所得份额，回放合法单次换页，按相对 Dense 的步末预测 latent 误差训练每个去噪步的线性评分器。
4. 在 city_walk 与 short_721 的两个 seed 上逐层开启纠偏，选择平均 LPIPS 排名前四分之一的稀疏层。用 bird_flight、snow_ski 和另外两个 seed 比较所选范围与关闭纠偏。结果写入 scope_results.csv，各行的 latent MSE 和 LPIPS 对照同输入 Dense。筛选使用四个原生 chunk，留出验证分别使用五个和八个 chunk，覆盖首次滚窗。两种模型的实际时长不同。

teacher.py 的 --modules 参数接入本模型标定的摘要、Risk 和补偿；--policy 加载重标定的层集合与逐步纠偏权重。该实现用于正确性和质量实验。原 Self-Forcing 默认 worker 继续使用原配置和优化核。

单条推理支持 --prompt 直接编码新提示词，也可以传 --embedding 做同输入配对。传 --modules 和 --policy 使用标定后的完整配置，--video 将结果解码为 MP4。

从仓库根目录运行，以下变量使用本机路径。环境需有上游推理依赖、torch、accelerate、diffusers 和 lpips；LongLive 的上游入口还需要 torchao。在本机可用 causal_forcing 环境，并将 /home/iflab/models/.tools/longlive_deps 加入 PYTHONPATH。

```bash
models=/home/iflab/models
code=reproduction/model_transfer
CUDA_VISIBLE_DEVICES=0 bash "$code/collect_training.sh" longlive \
  "$models/LongLive/LongLive2.0" "$models/LongLive-2.0-5B/verified.pt" \
  "$models/streaming_sparse/artifacts/model_transfer/longlive"
CUDA_VISIBLE_DEVICES=1 bash "$code/collect_training.sh" causvid \
  "$models/CausVid-Plus" "$models/CausVid-Plus-14B/causal_model.pt" \
  "$models/streaming_sparse/artifacts/model_transfer/causvid"
```

标定完成后，可用对应的 policy.json 生成单条视频。例如在 LongLive 上运行：

```bash
run="$models/streaming_sparse/artifacts/model_transfer/longlive"
python "$code/teacher.py" longlive --root "$models/LongLive/LongLive2.0" \
  --checkpoint "$models/LongLive-2.0-5B/verified.pt" \
  --prompt "A bird flies over a snow-covered forest" --seed 919 --chunks 5 \
  --modules "$run/modules" --policy "$run/policy.json" \
  --output "$run/bird_demo" --video "$run/bird_demo.mp4"
```

### A100 的 CUDA Graph 回放

新启动的迁移推理进程在 A100 上对无换页的单头 base_tiles 路径使用 CUDA Graph。每次回放传入该头的 Q、KV、摘要与 Risk 参数，按原算子顺序执行。窗口形状或配额变化时重新捕获。设置 `TRANSFER_BASE_GRAPH=0` 可复现原执行路径，`1` 可显式启用。

模块对照在 A100 上与已有扫描共享 GPU。输入取 forest_run、seed 113、第三个 chunk、第 1 层的真实 KV，把保存的 Q64 重复至原生 Q 长度。两套模型的全头、无纠偏注意力输出 BF16 逐位一致。含当前页摘要与选页、历史摘要已缓存的单层调用，四次交替热测的中位数分别为 LongLive 953.0 → 821.3 ms、CausVid-Plus 1121.3 → 947.2 ms。整段视频和集合纠偏层的实际收益待测。

### LongLive 集合纠偏归因实验

在相同环境用 `CUDA_VISIBLE_DEVICES=0 python reproduction/model_transfer/correction_study.py` 启动。输出位于 `streaming_sparse/artifacts/model_transfer/longlive/correction_study_v1`，按完整训练轨迹和每条视频复用结果。训练用四个场景 × 两个 seed 的五块轨迹，记录同位置三个候选的步末误差变化与 Reader 连续收益。分别拟合候选组的平均收益和组内差值。按场景留出时，在相同训练记录上重拟合原线性评分器作为局部对照。

开发集比较关闭纠偏、原评分器和新评分器；两种评分器各测单层 7、单层 8、两层合开及既有七层。用全片对 Dense 的平均 LPIPS 选定方案，再以海岸列车、温室两个新场景 × seed 1201、1202 复核。每条都跑到首次滚窗之后。holdout.json 保存相对关闭纠偏的配对差值，attribution.json 给出固定子集换评分器、固定评分器换子集以及二者的交互效应。开发与留出均值都改善时输出 validated_candidate.json，可通过 teacher.py 的 --policy 加载该实验配置。

### 大头数模型的 A100 内核

A100 默认启用分批换页评分与可变尾页的融合 attention。用 `TRANSFER_BATCHED_CORRECTION=0 TRANSFER_MIXED_KERNEL=0` 复现初始迁移参考路径。强制单个交换的训练回放使用原来记录干预的入口。

`TRANSFER_MULTIHEAD=1` 开启新实验路径。24 或 40 个头并行构建摘要和 Risk，SM80 CUDA 在一个 Q64 与一个头上融合精算和 rank8 补偿，使用各分组的真实 token 数。极端 logits 在 GPU 上按 tile 切回在线 softmax。Reader 复用两类合法交换共有的状态；仍使用各自标定的权重、保护页、配额和评分器。`TRANSFER_PACKED_SM80=0`、`TRANSFER_COMPACT_READER=0`、`TRANSFER_SHARED_READER=0` 分别用于隔离后端和两级 Reader 实现。

新的计算顺序会改变 BF16 生成轨迹。对同一场景做配对消融时，两边需要使用同一后端。恢复旧进程会继续使用该进程已加载的代码。

2026-12-04 在 A100 SXM4 80GB 上，第一个稀疏窗口及满窗的 CUDA 主核相对同卡 Dense 分别加速 3.65×、3.89×（5B）和 2.70×、3.63×（14B）。按照 Dense 实测吞吐和物理矩阵工作量核算，主核兑现 94.3%–99.7%，加入 K/V 与摘要重排、异常检查后为 75.0%–77.1%。原模型 A100 SM80 对应历史记录为 83.8% 和 77.0%。[原 SM80 实验](../../artifacts/video_runtime_v1/fixed15_cuda_pipeline/PROGRESS.zh.md)

同一模型中交替执行 Dense 与新实现，固定第 7 层纠偏，forest_run、kitchen_cook × seed 113、557。5B 的五段 157 帧在 A100 80GB PCIe 上为 22.30 → 19.85 s，四条均加速。14B 的三段 33 帧在 A100 SXM4 80GB 上为 30.27 → 31.56 s，四条均慢于 Dense。14B 短片只有第三段执行稀疏，两边均预填固定文本 KV，并共用末段 KV 暂存方案。计时包括 clean、KV 更新，排除 VAE。另测 5B 五段厨房视频，新版相对 Dense 的 LPIPS 为 0.06448，上一版为 0.07233，两种稀疏实现之间为 0.04109。

在多头 SM80 路径上叠加 `TRANSFER_CACHE_PACKED=1`，可在同一层、同一 chunk 内复用已重排的历史 KV。首次去噪步重排全窗，其余去噪步与 clean 更新当前页。重排内核按连续向量读取原始 KV，经共享内存和 ldmatrix 写入原 MMA 格式。clean 调用结束后释放该层缓存，运行时 reset 清除全部缓存。该开关会增加显存占用，精算、摘要补偿和异常回退仍使用相同输入。

`TRANSFER_OWN_SCALE=1` 单独控制实验性的 softmax 缩放。对于当前受保护页的 QK 峰值显著高于首个锚点页的查询行，使用当前页峰值估计稳定的归一化参考。精算集合保持一致，数值结果有 BF16 舍入差异。与历史缓存同时启用时，KV 与摘要合并打包并复用历史摘要。

`TRANSFER_FUSED_RISK=1` 在多头路径中将探针点积缩放、代表 token 数的对数偏置和 Risk 行归一化合为一个 Triton kernel。它同时写回 Reader 使用的 logits，沿用原归约和 FP32 运算顺序。该开关可独立于当前页峰值实验使用。

### 完整 Q 的内核复核

A100 SXM4 80GB，森林和厨房各两个 seed。第 1 个稀疏层使用每步原生的全部查询行和对应 KV，以原预算计算精算和摘要补偿，每个窗口都计入首步全窗打包、后续步增量打包、检查和回退。下表兑现率为同卡 Dense 加速比除以按矩阵工作量计算的理论加速。摘要构建、Risk 和 Reader 在这一计时段外。

| 模型与窗口 | Dense ms | 新内核含辅助 ms | 实测加速 | 理论加速 | 兑现率 |
|---|---:|---:|---:|---:|---:|
| 5B 首稀疏 | 10.648 | 3.189 | 3.339× | 3.872× | 86.23% |
| 5B 满窗 | 14.215 | 3.921 | 3.625× | 4.088× | 88.68% |
| 14B 首稀疏 | 7.923 | 3.203 | 2.474× | 2.786× | 88.80% |
| 14B 满窗 | 18.496 | 5.555 | 3.329× | 3.643× | 91.39% |

端到端另测同一张 SXM4 的四组热运行，启用上述三个实验开关及多头路径。5B 的 157 帧为 Dense 18.845 s、稀疏 17.164 s（1.098×）；14B 的 93 帧为 101.675 s、98.416 s（1.033×）。各四条均加速。均含 clean、KV 更新和首轮滚窗，排除 VAE。14B 的两条路径均预填固定 prompt 的文本 KV。

14B 单独启用历史打包缓存时，在 PCIe 上四条轨迹的两窗口兑现率也分别达到 89.91% 和 92.05%，80 次局部输出及回退标志与原多头 SM80 逐位相同。5B 使用新缩放生成四条 157 帧视频时，相对 Dense 的平均 LPIPS 从 0.09172 到 0.09140，同输入的新旧稀疏视频之间为 0.03689。这些开关默认关闭。

一次独立的森林视频全层复核中，在相同输入上分别记录所有稀疏层的 SM80 及 Dense CUDA 时间，首稀疏／满窗的兑现率为 5B 86.48%／87.76%（每窗 145 次），14B 88.56%／90.40%（每窗 390 次）。14B 四条 93 帧轨迹的全片 LPIPS 对 Dense 从 0.16328 变为 0.16163，两条改善，两条变差。新旧多头 SM80 之间的 LPIPS 平均 0.07693，最高 0.12299。

### 迁移模型的纠偏验证与主消融

5B 的开发集选出原七层评分器，四条独立滚窗视频上相对关闭纠偏的平均 ΔLPIPS 为 −0.000362，2/4 改善。14B 在四条开发轨迹上逐层扫描，从 39 个单层中选出九层；四条 93 帧留出视频上九层组合的平均 ΔLPIPS 为 +0.000108，2/4 改善。[5B 留出结果](correction_joint85/longlive/holdout.json) · [14B 逐样本结果](correction_joint85/causvid/scope_results.csv)

模块消融使用原表的 prompt、seed、80／480 帧和配对方式。截至 2026-12-07，5B 归档 164 条闭环和 68 条局部记录，14B 归档 190 条闭环和 94 条局部记录，共 516 条。逐样本 JSONL 中的 file 为运行目录中的原始文件名，局部行保存了 SSE 和 dense 能量。[测试口径](table_dec05/PROTOCOL.zh.md) · [5B 最终表](table_dec05/snapshot/longlive.md) · [14B 最终表](table_dec05/snapshot/causvid.md)

在原实验机器复跑时，脚本沿用工作区布局 `/home/iflab/models/streaming_sparse/artifacts/model_transfer/{table_dec05,correction_joint85}`。把相应目录中的入口脚本放入运行目录，准备模型权重、各模型标定产物、文本 embedding 和两个模型各自的结果子目录；GPU 绑定和 Python 环境在启动 shell 中指定。在 table_dec05 运行目录执行 `bash longlive.sh` 或 `bash causvid.sh` 启动主表，设置 `TABLE_SUPPLEMENT=1` 可运行跨场景与单头分步补充实验。


### 在另一台 A100 上单独优化内核

从本机复制目录 `/home/iflab/models/streaming_sparse/artifacts/model_transfer/kernel_inputs_dec07/` 到目标机任意位置。目录包含 forest_run、seed 113 的真实完整 Q/K/V、第一稀疏层标定参数与预算，5B 约 3.23 GiB，14B 约 9.82 GiB。可只复制所需模型子目录，保留 longlive 或 causvid 这一层目录名。这组实验输入单独传输，Git 中保存代码与数值结果。

从仓库根目录执行下面的命令，将路径替换为目标机数据目录。使用支持 BF16 Flash SDPA 的 PyTorch、Triton 和仓库 Python 依赖，SM80 CUDA 构建入口使用 `/usr/local/cuda/bin/nvcc`。模块测速直接读取已标定输入，无需加载视频生成器或 VAE。

```bash
data=/path/to/kernel_inputs_dec07
python reproduction/model_transfer/bench_kernel.py longlive --data "$data"
python reproduction/model_transfer/bench_kernel.py causvid --data "$data"
```

默认候选路径使用本次主消融的原数值缩放和历史打包复用，并核对输出与回退标志与原 SM80 路径逐位一致。加 `--own-scale` 可测试 12 月 4 日的峰值缩放与联合打包实验，输出额外列出相对原 SM80 的 NMSE。每个模型测首稀疏和满窗，覆盖全部去噪步与 clean；各步在同一输入上交替测 Dense、原 SM80、候选实现，首步计入全窗打包。摘要构建和 Risk 选页在计时段外。

[模块测速入口](bench_kernel.py) · [CUDA 精算、补偿与打包](../../local_experiments/video_runtime_v1/csrc/fixed15_attention.cu) · [打包调度](packed.py) · [异常回退](packed_retry.py) · [多头摘要与 Risk](multihead.py)

### A100 完整纠偏配置的实现实验

5B 七层和 14B 九层步末评分器可使用紧凑 Reader 归约、尾页摘要 CUDA Graph 和八头纠偏 CUDA Graph。推理时设置以下环境变量，按原始数值缩放运行。

```bash
export TRANSFER_MULTIHEAD=1 TRANSFER_CACHE_PACKED=1 TRANSFER_FUSED_RISK=1
export TRANSFER_OWN_SCALE=0 TRANSFER_BATCH_READER_POLICY=1
export TRANSFER_COMPACT_STATES=1 TRANSFER_GRAPH_TAIL=1 TRANSFER_GRAPH_READER=1
```

两种模型各自使用原标定权重、预算和层范围。Reader 的高精度回退按每八个头及完整／尾部 Query 区间单独触发。改变这个范围会改变选页，本轮在一条 5B 轨迹的第 29 层、第 0 步复现了该差异。CUDA Graph 路径逐次载入当前层参数和去噪步评分器，并对触发的原分组回退。显存有限时，可通过 `TargetAttention.packed_cache_last_layer` 指定最后一个跨步保留已打包 KV 的层；其余层使用相同的快速打包与混合 attention。

[Reader 归约](swap_gain.py) · [八头纠偏与回退](graph_reader.py) · [尾页摘要重放](tail_summary.py)

在上述八头路径上，`TRANSFER_INLINE_MASS=1` 把四代表的 FP32 logsumexp 合入 Reader 页归约，`TRANSFER_PAIRED_FALLBACK=1` 让触发 FP64 回退的当前池和历史池共享页面响应。两个池仍各自归一化背景并独立评分。CausVid 使用本目录的首帧保护滚窗入口时，可另设 `TRANSFER_REUSE_HISTORY=1`，跨 chunk 复用保留下来的完整历史块摘要。新提交的块、首帧和紧随其后的非整块前缀按原路径重算。LongLive 每次对窗口重新施加 RoPE，继续从本次传入的 K 构建历史摘要。

本机 A100 SXM4 80GB 热测中，5B 的 509 帧由上一版 63.786 秒降到 62.351 秒，同输入 dense 为 69.004 秒；14B 的 489 帧由 576.107 秒降到 558.368 秒，dense 为 613.631 秒。长片各一条。两条 prompt × 两个 seed 的短片上，5B 的 157 帧和 14B 的 93 帧分别达到 dense 的 1.0285× 和 1.0274× 生成速度。全部十条新旧配对的 latent 逐元素相等。逐样本 JSON、CUDA 分阶段计时与理论节省计算保存在本机 `streaming_sparse/artifacts/model_transfer/archive/kernel_reader_next/`。

### 稳定选页与普通 Reader 优化

在上一节的多头、紧凑 Reader 和融合质量归约配置上，以下三个实验开关可以组合使用。

```bash
export TRANSFER_PAGE_TOPK=1 TRANSFER_MERGE_SHARDS=1 TRANSFER_READER_COEFF=1
```

`TRANSFER_PAGE_TOPK` 只取 Risk 配额和纠偏候选池实际需要的页数。排序键包含 FP32 分数与原页号；同分保持原页序，当前块的 own 页仍按原规则保护。`TRANSFER_MERGE_SHARDS` 将普通 Reader 分片的 softmax、归一化质量和状态求和合入同一核，保留各自的 FP64 运算顺序。`TRANSFER_READER_COEFF` 将已经按 BF16 舍入的页系数按读取顺序打包，一次载入四个响应，乘加保持 FP32。高精度回退继续使用原来的八头和查询区间。

本轮 A100 SXM4 80GB 长片配对中，5B 的 509 帧为 dense 69.182 秒、上一版 62.432 秒、三项优化 60.580 秒；14B 的 489 帧分别为 612.544、555.237、542.382 秒。对 dense 的全片加速分别为 1.1420× 和 1.1294×。两张 A100 上的 14 组最终配对均逐元素核对 latent 相等。完整计时、理论节省量与模块占比见本机 `streaming_sparse/artifacts/model_transfer/archive/kernel_route_dec08/RESULTS.zh.md`。

### 集合纠偏候选复用与评分特征融合

在上一节的三个开关及批量 Reader 策略上，设置 `TRANSFER_COMPACT_POLICY=1` 可复用当前与历史候选池的首项，并用前缀和写回发生换页的行。再设置 `TRANSFER_POLICY_FEATURES=1` 可融合十维特征的构造与标准化。两项均为实验选项。评分权重、预算、可交换的分区及高精度回退范围沿用各模型原有配置。

A100 PCIe 上，LongLive 5B 的四条 509 帧配对平均由上一版 71.098 秒降至 70.817 秒，dense 为 86.203 秒，2/4 条快于上一版。A100 SXM4 上，CausVid-Plus 14B 一条 489 帧配对由 542.461 秒降至 531.910 秒，dense 为 615.797 秒。前者兑现了估计理论可省时间的 53.9%，后者为 41.2%。最终组合的 13 条配对逐元素核对 latent 相同。完整逐条结果、分模块占比与理论口径在本机 `streaming_sparse/artifacts/model_transfer/archive/kernel_policy_dec08/features/RESULTS.zh.md`。

### Risk 查询采样与归约布局

在上述多头路径上设置 `TRANSFER_RISK_PROBES=1`，可直接将采样查询写成 BMM 使用的按头布局，并切换到实测较快的 Risk 分块。原生满窗完整选页在 LongLive 5B 上由 1.632 降至 1.555 ms，在 CausVid-Plus 14B 上由 1.987 降至 1.886 ms。两模型共 12 条闭环配对的最终 latent 与上一版逐元素一致。14B 的 93 帧视频实省 0.213 秒，按各窗口调用次数估计选页节省 0.193 秒；5B 长片 2/4 条更快。实验记录保存在本机 `streaming_sparse/artifacts/model_transfer/archive/kernel_risk_dec09/RESULTS.zh.md`。

### A100 打包、摘要写入与主核预取实验

以下为早期独立开关的实现说明。A100 完整推理的当前默认值见[配置](transfer_preset.py)。

- `TRANSFER_PACK_IO=1` 使用原有 CUDA 融合准备核，跨去噪步保留打包后的历史摘要，并在查询长度已对齐时直接传入 Q。首帧、缩放策略和数值回退由原配置控制。
- `TRANSFER_DIRECT_SUMMARY=1` 为当前 chunk 保留每层全窗摘要，历史只写一次，当前完整页重算后直接写入相应区域，尾页仍沿用有效 token 的原计算。
- `TRANSFER_PREFETCH_128=1` 在迁移版 attention 主核加载 KV 和摘要时向 L2 请求 128 字节预取。首次运行按需编译独立的 SM80 二进制。

14B 缓存范围由已有的 `TargetAttention.packed_cache_last_layer` 控制。对照基线使用 2，扩容实验使用 26。93 帧实验中，扩容配置约需额外 16 GiB 的 PyTorch 峰值显存。5B 的 509 帧四条配对中，单开融合打包没有稳定收益；按原打包方式同时启用 128 字节预取和摘要直接写入，相对上一轮平均省 0.326 秒，3/4 条改善。分组计时、同缓存对照、逐条 latent 核对及理论时间分解见本机 `streaming_sparse/artifacts/model_transfer/archive/kernel_packio_dec09/RESULTS.zh.md`。

### 共享主干和纠偏代表值实验

`TRANSFER_BACKBONE_RMS=1` 在 5B、14B 原生迁移入口的 BF16 推理中复用 Self-Forcing 的 RMS 数据流，保留 PyTorch FP32 均值和 BF16 舍入点。`TRANSFER_BACKBONE_ROPE=1` 在 14B 原生网格上执行同一 FP64 旋转，支持 40 个头。两项主干开关在比较 Dense、稀疏、LightForcing 和 Forcing-KV 时应使用相同设置。LongLive 2.0 原生推理已经启用 Triton RoPE 和 adaLN。

`TRANSFER_READER_VALUES=1` 将纠偏用的 rank8 投影、四代表 Haar 重建和页均值相加合在一次读取中。三个开关均为实验选项。A100 SXM4 隔离计时、逐条生成耗时和新旧 latent 差异见本机 `streaming_sparse/artifacts/model_transfer/archive/pointwise_dec10/RESULTS.zh.md`。

2026-12-12 同一张 A100 SXM4 的 30 秒热测使用上述三项开关，四方法共享适用的主干优化。每模型两条 prompt × 两个 seed，LongLive 5B 从 Dense 的 65.88 秒降至 56.10 秒（1.174×），CausVid-Plus 14B 从 562.71 秒降至 474.71 秒（1.185×）。两模型的 Forcing-KV 和 LightForcing 仍更快。seed 701 的 16 条成片与优化前 VBench 归档逐字节相同。见 [四方法耗时、逐窗开销和计算量](vbench_pilot/long_dec12/RESULTS.zh.md) 与 [实验入口](vbench_pilot/README.zh.md#优化后-30-秒同卡热测)。
