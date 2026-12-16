# A100 SXM4 与原生主干 LightForcing 的对照

[本轮结果](RESULTS.zh.md) · [上轮 online](../online/RESULTS.zh.md) · [迁移入口和资产](../../../FILES.zh.md)

## 比较对象

- **LightForcing** 使用 LongLive 2.0 5B 或 CausVid-Plus 14B 原有主干，采用[既有流式适配](../../baselines.py)。沿用上游长片稀疏度日程和两阶段排序，12 帧窗口，首块 Dense，其后所有层和 clean 进入该方法。保留每帧 880 或 1,560 个 token 的有效尾块。此处的“原生”指关闭本项目的主干优化。两种模型的权重、去噪步、首帧和 RoPE 语义沿用各自的迁移入口。
- **online** 使用上轮已经验证的[稀疏实现](../online/PROTOCOL.zh.md)和优化主干。
- **sxm** 在 online 的基础上优化投影与缓存，保留相同摘要、Risk、权重、精算比例、当前和历史份额、换页层、步数、精度回退及 sparse clean。前两个 chunk 与后续第 0 层走 Dense。按原先的预算和保护，5B 满窗精算 56 页，14B 为 74 页。

这组数字比较各自配置的实际生成速度，包含主干差异。比较同一主干上的注意力方法可查看[历史同主干实验](../../hot_pcie/RESULTS.zh.md)。两组实验的显卡型号与热状态也有不同。

## 运行

从仓库根目录进入已有的[本机实验环境](../PROTOCOL.zh.md)。以下命令使用独占的 A100 SXM4 80GB。输出目录按实验分开，因为同名正式结果会被复用。

```bash
export CUDA_VISIBLE_DEVICES=0
run=reproduction/model_transfer/vbench_pilot/run.sh
out="$PWD/artifacts/model_transfer/results/native_light/replay_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"

# 每个方法在模型加载前确定主干实现
for model in longlive causvid
do
  bash "$run" --benchmark-long "$model" "$out/native" --hot lightforcing --native-light
  bash "$run" --benchmark-backbone "$model" "$out/${model}_block.json" --sxm
done

# 5B 的三套主干分别构建，在同一进程交替运行
bash "$run" --benchmark-long longlive "$out/paired" \
    --hot lightforcing online sxm --separate-backbones --hot-pairs

# 14B 只切换六个方阵投影，复用一套主干权重
bash "$run" --benchmark-long causvid "$out/square" --hot online sxm --shared
```

单独运行实验版使用 `--benchmark-long 模型 目录 --hot sxm`。`--hot default` 测量[后续默认版 sxm_v2](followup/RESULTS.zh.md)，两版分开记录。既有 `--shared` 与 `--hot online` 的行为不变。

[测速入口](../../long_benchmark.py)在构造原生主干之前清除 `TRANSFER_*` 环境变量。配置在每轮前单独恢复，因为 RMSNorm 和部分 KV 实现在模型加载时就已经绑定。在预热阶段，[KernelCounts](../../long_profile.py)记录实际调用，原生 LightForcing 应为零。单独省略 `--shared` 仍会继承旧脚本开启的 RMSNorm 和 RoPE，复现实验时使用上面的显式入口。

## 实现与局部实验

| 模型 | 相对 online 新增开关 | 生效位置 |
| --- | --- | --- |
| 5B | `TRANSFER_ROTATED_K5=1` | [主干 KV](../../../transfer_backbone.py)在一个 chunk 的不同前向之间复用位置不变的 K。[CUDA 内核](../../../csrc/backbone_sm80.cu)按 LongLive 的舍入顺序融合 RMSNorm 和 RoPE。 |
| 5B | `TRANSFER_PANEL5=1` | [分块投影](../../../transfer_linear.py)将 7,040 个 token 切成 6,912 行和 128 行，按行写回同一输出。六个方阵和 FFN 下投影使用这一划分。 |
| 14B | `TRANSFER_SQUARE=1` | 每层的自注意力 Q、K、V、O 和交叉注意力 Q、O 用 [cuBLASLt](../../../csrc/linear_sm80.cc) 的固定方案，保留 FFN 原始实现。 |

[单层回放](../../bench_backbone.py)加载第 7 层权重，固定 seed 701，使用相同的 BF16 随机输入、文本特征和满窗缓存。自注意力入口记录 Q、K、V 后直接返回 Q。其余矩阵投影、归一化、交叉注意力、FFN 和块内缓存更新照常运行。逐项检查 Q、K、V、块输出和两份原始缓存，随后每种方法预热 3 次、交替计时 9 次取中位数。14B 的模型外滚窗只计入整段。

持续负载筛选在上述单层之后独立回放一条真实满窗的稀疏注意力，使用 forest_run / 113、第 1 层、step 0，5B 取第 4 块，14B 取第 7 块。两部分各自固定输入。每批执行 16 次组合调用，用 CUDA Event 测整批再除以 16。先持续预热 23 批，再正序和反序各一轮，每种配置预热 6 批、记录 13 批，合并 26 次取中位数。详见[隔离结果](modules.json)中 `sustained.panel_block_longlive` 和 `sustained.block_causvid` 的 `measurements`。这里 `native` 指 5B 前 6,912 行使用原始 addmm 的候选，与 LightForcing 无关。

## 计时和核对

目标时长 30 秒、480 帧。按原生完整块计算，5B 为 16 块和 509 帧，14B 为 41 块和 489 帧。使用 VBench 长片清单的 UMT5 嵌入与固定初始噪声。计时包含去噪、clean、KV 更新和同步，排除加载、预热、文本编码、VAE、编码和检查。LightForcing 的选块数量随时间变化，完整预热一条。稀疏方法预热至首次满窗。显卡未锁频，以秒为间隔记录设备负载、温度、功耗和 SM 频率。

旧版和新版稀疏输出对照对应输入的上轮 online。LightForcing 对照同输入的历史 LightForcing。对每条保存的 BF16 latent 核验哈希、有限值、形状及逐位差异。不同算法各自保留相对 Dense 的原有误差。所有配对检查 GPU UUID、同一初始噪声及同卡其他进程活动。5B 三套模型同时驻留时，计时记录的峰值包含其他两份权重。
