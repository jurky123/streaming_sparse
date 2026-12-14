# 在线回退和 Reader 批处理的复现方法

[本轮结果](RESULTS.zh.md) · [资产位置](../../../FILES.zh.md) · [原版开关](../../hot_pcie/PROTOCOL.zh.md)

## 实现范围

实验名 `online`。它在 `ranked` 的基础上依次开启以下四项，可以按表中的中间版本单独测相邻两项。实验入口在[长片驱动](../../long_benchmark.py)中显式设置各开关。推理默认值保持原样。

| 实验名 | 新增开关 | 范围与实现 |
| --- | --- | --- |
| `split_risk` | `TRANSFER_SPLIT_RISK` | 14B 满窗普通层的 [Risk](../../../csrc/joint_risk.cuh) 在处理前 512 页后，用两个 warp 分担剩余 6 页。 |
| `planes` | `TRANSFER_PLANES_14B` | 14B 原生 KV 路径提前合并选页掩码和摘要权重。每个线程按相同通道顺序读回[精算输出](../../../../../local_experiments/video_runtime_v1/csrc/fixed15_attention.cu)，复用行归一化倒数。 |
| `grouped` | `TRANSFER_GROUP_POLICY` | 两模型将完整 Q64 的[决策特征](../../../compact_policy.py)按全部头批量生成，保留每 8 头的矩阵向量乘法和回退范围。在同次纠偏内复用页系数。只有一个查询块的尾段仍按 8 头计算。 |
| `online` | `TRANSFER_ONLINE_RETRY` | 两模型只给触发重算的头打包代表值。每个被标记的 Q64 使用一个线程块，按 LUT 顺序对真实 KV 计算，再按 16 页一组做补偿。[SM80 实现](../../../../../local_experiments/video_runtime_v1/csrc/online_retry.cuh)保留[原 Triton 路径](../../../packed_retry.py)的指数、归约及 BF16 矩阵乘累加顺序。 |

新回退仅用于已对齐的迁移原生 KV、每头最多 128 个查询块、最多 80 个精算页的情况。原 Triton 回退继续作为参照。Reader 仍保留分步舍入。曾经测试的[乘加融合](../../hot_pcie/archive/reader_fma/RESULTS.zh.md)没有加入任何一档。

## 隔离测试

先按[环境说明](../PROTOCOL.zh.md)准备上游主干和捕获。以下命令从仓库根目录执行，使用本机已有空闲 A100。指定 `CUDA_VISIBLE_DEVICES` 选择测试卡。新建独立运行目录，计时文件名相同时入口会复用已有结果。

```bash
run=reproduction/model_transfer/vbench_pilot/run.sh
out=artifacts/model_transfer/results/online/replay_$(date +%Y%m%d_%H%M%S)
mkdir -p "$out"
for model in longlive causvid
do
    bash "$run" --benchmark-hot "$model" "$out" --hot ranked online --cycle --all-retries
done
```

`--cycle` 在满窗回放所有去噪步和 clean。`--all-retries` 在计时外把标记全部置一，对同一组实际选页比较新旧回退。表内的独立回退计时取自 Risk 初选后的单核测量，完整周期和上述命令按模型配置执行 Reader。第 1 层取整块 Q，其余层复制所存的一块 Q64。

初筛在另一张 A100 80GB PCIe 上独立进行。14B 满窗非纠偏 Risk 三组中位数由 0.846、0.841、0.848 ms 到 0.810、0.809、0.811 ms，每组均为 19/19 轮更快。主核候选 `ep17` 连同摘要偏置准备，在第 1、7 层分别由 5.576、5.768 ms 到 5.417、5.583 ms，两组均为 24/24 轮更快。核对了有效输出及回退标志。原有 16 个 kernel 的 SM80 指令与接入前一致，新增主核和回退也分别与隔离候选一致。[原始初筛数据](records/pcie_screen.json)

曾测试把尾段也按全部头合并。14B 第 7 和 38 层分别有 76、36 个归一化特征元素改变，最终版保留尾段原分组。摘要值矩阵乘法按相邻 BF16 对直接累加的版本也有差异，最终版本对 K 与 V 使用相同排列，并恢复分母的原归约树。

## 30 秒视频

```bash
for model in longlive causvid
do
    bash "$run" --benchmark-long "$model" "$out" --hot ranked online dense --shared --with-profile
done
```

用同一组输入做热测。每个模型分别记录 `timed_7_701_*.json` 及对应的 BF16 latent。正式计时之后另跑 `profile_7_701_*.json`，由 [WindowTrace](../../long_profile.py) 分块记账。各模块计时和实际生成时间来自两次独立执行，分别校验输出哈希。主核回退与 Reader 回退分开统计。

单条差值落在波动范围时，使用同一输出目录继续两提示词和两个 seed 配对。已完成的 ID 7、seed 701 直接复用。此时只需复测两条稀疏路径，Dense 只参与第一条的加速比。

```bash
bash "$run" --benchmark-long longlive "$out" --hot ranked online --shared --hot-pairs
```

设置 `--shared` 时 Dense 和两种稀疏版本使用同一共享主干，线性层沿用 PyTorch。5B 和 14B 分别沿用自己的标定目录，首帧和 own 保护、相对 RoPE、非锚点 10% 预算、前两块全 Dense、后续第 0 层 Dense、稀疏 clean 和 clean 不纠偏都保持不变。
