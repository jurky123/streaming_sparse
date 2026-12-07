# LongLive 2.0 5B 与 CausVid-Plus 14B 迁移实验

以 803e400 的自然 Page64 配置 A 为起点。LongLive 使用 NVlabs/LongLive 的 LongLive2.0（7c662b8），CausVid-Plus 使用 GoatWu/CausVid-Plus（b3e1ff9）和 lightx2v 发布的九步因果蒸馏权重。两套模型各自拟合稀疏模块。

| 参数 | LongLive 2.0 | CausVid-Plus |
|---|---:|---:|
| Transformer 层数／头数 | 30／24 | 40／40 |
| 每帧 token／每块 latent 帧数 | 880／8 | 1560／3 |
| 去噪步数 | 4 | 9 |
| 窗口 latent 帧数 | 32 | 21 |

首帧、其他历史、当前块独立分页，部分页使用有效 token 数参与归一化。历史 clean 块保留页边界。前两块及第 0 层走原生 dense，clean 禁用集合纠偏。以原配置的非锚点 10% 为计算上限，使用 5%、7.5%、10% 三档统一总预算，联合重选当前／历史份额。

### 下载已标定的稀疏模块权重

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
  "$models/model_transfer_runs/longlive"
CUDA_VISIBLE_DEVICES=1 bash "$code/collect_training.sh" causvid \
  "$models/CausVid-Plus" "$models/CausVid-Plus-14B/causal_model.pt" \
  "$models/model_transfer_runs/causvid"
```

标定完成后，可用对应的 policy.json 生成单条视频。例如在 LongLive 上运行：

```bash
run="$models/model_transfer_runs/longlive"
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

在相同环境用 `CUDA_VISIBLE_DEVICES=0 python reproduction/model_transfer/correction_study.py` 启动。输出位于 `model_transfer_runs/longlive/correction_study_v1`，按完整训练轨迹和每条视频复用结果。训练用四个场景 × 两个 seed 的五块轨迹，记录同位置三个候选的步末误差变化与 Reader 连续收益。分别拟合候选组的平均收益和组内差值。按场景留出时，在相同训练记录上重拟合原线性评分器作为局部对照。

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

在原实验机器复跑时，脚本沿用工作区布局 `/home/iflab/models/model_transfer_runs/{table_dec05,correction_joint85}`。把相应目录中的入口脚本放入运行目录，准备模型权重、各模型标定产物、文本 embedding 和两个模型各自的结果子目录；GPU 绑定和 Python 环境在启动 shell 中指定。在 table_dec05 运行目录执行 `bash longlive.sh` 或 `bash causvid.sh` 启动主表，设置 `TABLE_SUPPLEMENT=1` 可运行跨场景与单头分步补充实验。


### 在另一台 A100 上单独优化内核

从本机复制目录 `/home/iflab/models/model_transfer_runs/kernel_inputs_dec07/` 到目标机任意位置。目录包含 forest_run、seed 113 的真实完整 Q/K/V、第一稀疏层标定参数与预算，5B 约 3.23 GiB，14B 约 9.82 GiB。可只复制所需模型子目录，保留 longlive 或 causvid 这一层目录名。这组实验输入单独传输，Git 中保存代码与数值结果。

从仓库根目录执行下面的命令，将路径替换为目标机数据目录。使用支持 BF16 Flash SDPA 的 PyTorch、Triton 和仓库 Python 依赖，SM80 CUDA 构建入口使用 `/usr/local/cuda/bin/nvcc`。模块测速直接读取已标定输入，无需加载视频生成器或 VAE。

```bash
data=/path/to/kernel_inputs_dec07
python reproduction/model_transfer/bench_kernel.py longlive --data "$data"
python reproduction/model_transfer/bench_kernel.py causvid --data "$data"
```

默认候选路径使用本次主消融的原数值缩放和历史打包复用，并核对输出与回退标志与原 SM80 路径逐位一致。加 `--own-scale` 可测试 12 月 4 日的峰值缩放与联合打包实验，输出额外列出相对原 SM80 的 NMSE。每个模型测首稀疏和满窗，覆盖全部去噪步与 clean；各步在同一输入上交替测 Dense、原 SM80、候选实现，首步计入全窗打包。摘要构建和 Risk 选页在计时段外。

[模块测速入口](bench_kernel.py) · [CUDA 精算、补偿与打包](../../local_experiments/video_runtime_v1/csrc/fixed15_attention.cu) · [打包调度](packed.py) · [异常回退](packed_retry.py) · [多头摘要与 Risk](multihead.py)
