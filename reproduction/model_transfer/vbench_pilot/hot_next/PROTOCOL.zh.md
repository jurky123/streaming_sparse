# A100 迁移热点实验复现

[本轮实测结果](RESULTS.zh.md)使用[上轮相同模型、权重和推理设置](../hot_dec12/PROTOCOL.zh.md)。默认推理不启用本轮开关。下列命令从仓库根目录执行，使用本机模型文件、各自的标定模块、换页策略、文本嵌入和原 CUDA 环境。每次换目录，防止已有计时被跳过。

## 先检查实际张量

`run.sh --benchmark-hot` 的 `--hot` 参数依次接收参照版本和候选版本。在首次和重复调用上统计输出、Risk、初选、纠偏后 ID 和重算标志的差异数。交替运行顺序，前三轮预热，随后九轮取中位数，每轮两次调用。

```bash
run=reproduction/model_transfer/vbench_pilot/run.sh
bash "$run" --benchmark-hot longlive /tmp/local5 --hot fast aligned
bash "$run" --benchmark-hot causvid /tmp/local14 --hot fast aligned
```

本地 Q/K/V 捕获来自 `/home/iflab/models/streaming_sparse/artifacts/model_transfer/` 下 `kernel_inputs_dec07/<模型>/forest_run_113` 和 `<模型>/forest_run_113`，使用 step 0。5B 的首次稀疏与满窗样例取 chunk 2、4，14B 取 2、7。满窗覆盖第 1、7 层和第 29 或 38 层。14B 还检查第 3 层原生 KV 路径。完整视频的热测不依赖这些捕获。

## 复现已通过整段核对的组合

```bash
run=reproduction/model_transfer/vbench_pilot/run.sh
bash "$run" --benchmark-long longlive /tmp/full5 --hot aligned --with-profile
bash "$run" --benchmark-long causvid /tmp/full14 --hot direct --with-profile
```

上面每条命令先预热，再生成一条 30 秒 latent，最后独立回放分项计时。5B 预热 5 块，14B 预热 8 块。计时目标 480 帧，按原生块对齐到 509、489 帧。需要另测 Dense 时使用 `--hot dense`。要复现对照可在单独目录指定 `--hot fast`。正式计时写到 `timed_7_701_<版本>.json` 和同名 `.pt`，分项写到 `profile_7_701_<版本>.json`。核对 `noise_sha256`、`latent_sha256`、`shape`、`uuid` 和开关。计时之外可把两份 latent 的 CPU 张量转为连续布局，调用 `.view(torch.int16)` 后逐个比较 BF16 位型。

在普通 VBench 生成实验中，可在子 shell 内运行 `source reproduction/model_transfer/vbench_pilot/hot_next/aligned.env`（5B）或 `source reproduction/model_transfer/vbench_pilot/hot_next/direct.env`（14B）再启动任务。两份配置分别从正式计时的环境变量核对，不设置 GPU 编号，不改变任务清单。

## 实现与开关

版本依次累加。表内每个开关在环境中使用 `TRANSFER_` 前缀，值为 1。前四轮见[此前记录](../hot_dec12/PROTOCOL.zh.md)。计时入口以 [HOT_STAGES](../long_benchmark.py) 为准。

| 版本 | 新增开关 | 实现 |
| --- | --- | --- |
| fused | `PROBE_MM`、`PAGE_ENCODING` | M16 矩阵乘写回前完成缩放与偏置，保留 FP32 乘加次序。满窗时在同层同块内复用历史 Reader 页编码，重复步骤只更新当前页。 |
| warp | `WARP_FOLD`、`WARP_GAINS`、`PAGE_FEATURES` | warp 内交换归约中间值，沿用原先求和顺序。每个换页动作的 16 个分量共享 FP64 倒数，使用融合余数修正商。完整页按原有精度做 K 和 V 特征投影。 |
| compact | `SHORT_TAIL`、`SPLIT_RETRY` | 14B 当前尾页只计算 8 个有效 token，仍写四个代表。主核标记需要重算的 Q64 用两个 Q32 处理。 |
| direct | `DIRECT_SUMMARY`、`RETRY_TWO` | 首次写入历史摘要时预留当前摘要区，后续每个步骤就地更新。重算使用两级流水，保持四个 warp。 |
| aligned | `ALIGNED8`、`HISTORY_TAIL`、`DEFER_RETRY` | 以 8 个 token 为单位屏蔽无效列。5B 预合并摘要偏置，14B 原生 KV 复用页偏移。历史尾页按实际长度计算。Reader 高精度回退先检查稳定条件，困难动作仍调用原完整计算。 |

另有候选 `joint`，在 `aligned` 上增加 `TRANSFER_JOINT_RISK=1`。只用于固定的两种满窗形状且当次没有 Reader 的调用。此时摘要打包提前到选页之前，分项计时仍计入打包，单独记录 `early_encode_calls`。可以先用 `--benchmark-hot` 入口传入 `--hot aligned joint` 做局部配对。

[多头入口](../../multihead.py) · [CUDA 与 Triton 包装](../../hot_sm80.py) · [Reader 编码缓存](../../reader_cache.py) · [高精度回退](../../retry_scores.py) · [主核准备](../../packed.py) · [CUDA 主核](../../../../local_experiments/video_runtime_v1/csrc/fixed15_attention.cu) · [逐窗计时](../long_profile.py)

## 统计边界

主表保留旧版 Dense 的逐块吞吐参照，加速比取同模型同输入的 Dense 耗时除以稀疏实测时间。整段用同步前后墙钟，分项用 CUDA event，Reader 回退计时嵌套在 Reader 中。检查每一块的实际页数、配额、原生 KV 调用数、纠偏数、重算标志数量和高精度回退分区。本轮的 profile 另记录每次调用触发重算的头与查询块总数的直方图。曲线和整段均按实测调用次数加权。

`isolated.json` 记录模块计时，统一为毫秒。完整页投影对照用 `base`，当前和历史分别采用 `hh2` 和 `hh3`。Reader 归约采用 `8_4`，收益核采用 `81616`，主核在 5B 采用 `k04`，14B 采用 `k19`。同一文件内其他形状供复查。FP64 余数修正、GEMM 分块与尾页特化的逐位结果仅代表实测输入和当前 SM80 编译环境。
