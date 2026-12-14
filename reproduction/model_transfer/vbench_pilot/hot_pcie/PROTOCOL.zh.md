# A100 PCIe 复现说明

使用[上轮环境和迁移资产](../hot_next/PROTOCOL.zh.md)，从仓库根目录执行。每组实验使用新的输出目录，避免跳过已有的整段计时。稀疏实现的参照分别为 5B `aligned`、14B `direct`。两者都包含上轮的 RMSNorm、适用的 RoPE 和稀疏侧代表值重建。两个模型的预算、换页候选、评分器和激活位置沿用各自的迁移标定。

## 隔离回放

```bash
run=reproduction/model_transfer/vbench_pilot/run.sh
bash "$run" --benchmark-hot longlive /tmp/replay5 --hot aligned stream --cycle
bash "$run" --benchmark-hot causvid /tmp/replay14 --hot direct stream --cycle
```

使用 `forest_run_113` 实际轨迹。第 1 层有整块 Q，其余位置将捕获的一块 Q64 复制到当前块长度，K、V 都取对应的原始整窗。首次和重复调用检查初选 ID、Risk、纠偏后 ID、回退标记和输出。`--cycle` 还在满窗每轮重置历史摘要和打包缓存，顺序执行 5B 的 4 次去噪和 1 次 clean，或 14B 的 9 次去噪和 1 次 clean。两版顺序交替，预热 3 轮，随后 9 轮取中位数。这项回放没有运行主干，也不覆盖跨 chunk 的历史复用。完整生成会覆盖这些操作。

## 整段热测与逐窗记录

```bash
run=reproduction/model_transfer/vbench_pilot/run.sh
bash "$run" --benchmark-long longlive /tmp/run5 --hot dense aligned stream --with-profile
bash "$run" --benchmark-long causvid /tmp/run14 --hot dense direct stream --with-profile
bash "$run" --benchmark-long longlive /tmp/paired5 --hot aligned dense stream --hot-pairs
```

长片 ID 7、seed 701。目标为 480 帧，按照原生块长向上取整，5B 运行 16 个块，14B 运行 41 个块。计时从已有文本嵌入和初始噪声进入生成开始，含去噪、clean、缓存维护和 GPU 同步，排除 VAE、导出和评测。`--with-profile` 在正式计时后另跑一次，逐窗用 CUDA Event 计时。`--hot-pairs` 使用 ID 7 和 1 各配 701、702 两个 seed，按正、反、反、正顺序运行。每组比较中所有方法使用相同 GPU 和噪声。比较保存的连续 BF16 latent 的 SHA-256，另核对同一输入各版的逐元素位模式。Dense 是计时参照，稀疏输出与本模型的旧稀疏版本配对。

## 稀疏路径开关

`--hot` 取 [HOT_STAGES](../long_benchmark.py) 的累计组合，以下各组接在 `aligned` 之后。[stream.env](configs/stream.env) 包含完整开关，供脱离测速程序的独立进程使用。普通生成的默认值保持不变。

| 组合 | 新增 TRANSFER_ 开关 | 影响 |
| --- | --- | --- |
| joint | JOINT_RISK | 满窗且不纠偏时提前打包摘要，直接使用打包 K 计算 Risk。保留四项评分及原 FP32 累加顺序。 |
| native | NATIVE_5B | 5B 直接读原生 KV，保留摘要偏置以及原有效长度。 |
| tiled | NATIVE_ALL、QUERY_COPY、INLINE_TAIL、STAGE_TAIL | 14B 前两层也直接读 KV，避免重复复制 Q，当前尾页直接写摘要，历史尾页复用补零的暂存区。 |
| tiled | TILED_READER、CURRENT_VALUES | 重排候选状态的线程映射和归约，满窗复用已编码的历史时只重建当前代表值。 |
| stream | SHORT_RETRY | 共用 Reader 高精度重算中的分母、端点质量和向量归约。困难动作仍走完整回退。 |

## 共享主干与四方法对照

```bash
run=reproduction/model_transfer/vbench_pilot/run.sh
bash "$run" --benchmark-backbone longlive /tmp/block5.json
bash "$run" --benchmark-backbone causvid /tmp/block14.json
bash "$run" --benchmark-long longlive /tmp/shared5 --hot forcingkv lightforcing dense stream --shared --with-profile
bash "$run" --benchmark-long causvid /tmp/shared14 --hot dense stream forcingkv lightforcing --shared --with-profile
```

`--benchmark-backbone` 使用第 7 层实际权重、固定随机输入和满窗缓存，记录真实的 Q、K、V 并直接返回 Q 来隔离自注意力数学部分。核对 Q、K、V、输出及缓存两部分的 BF16 位模式。LayerNorm、线性层、交叉注意力和 FFN 保留。每个配置热身 3 次，再正反交替 9 次取中位数。14B 的单层回放不含模型外的滚窗移动，该项单独测量。

`--shared` 对四种方法统一开启 `TRANSFER_ROW_RMS`、`TRANSFER_BLOCK_NORM`。5B 额外开启 `TRANSFER_STREAM_KV5`、`TRANSFER_TEXT_KV5`，14B 额外开启 `TRANSFER_STREAM_KV14`、`TRANSFER_DIRECT_QKV14`。全部开关均在加载模型前设置。5B 的文本 KV 按上游 `is_init` 的重置重新计算，相对位置按当前窗口索引刷新。14B 仍按原 FP64 顺序旋转，每次移动从原始首帧重算锚点。14B 的滚窗只在完整生成时集成核对。

5B 预热至第 5 个块，14B 至第 8 个块。LightForcing 在两个模型均预热完整日程。逐窗诊断仅对 Dense 和本方法运行。四种方法分别与自己优化前相同输入的 latent 比较位模式。Forcing-KV 与 LightForcing 均沿用[原目标模型适配](../README.zh.md)，保持各自预算与调度。

## 换页打分与归约

```bash
run=reproduction/model_transfer/vbench_pilot/run.sh
bash "$run" --benchmark-hot longlive /tmp/fold5 --hot stream fold --cycle
bash "$run" --benchmark-hot causvid /tmp/fold14 --hot stream fold --cycle
```

`fold` 在 `stream` 之上设置 `TRANSFER_PAIRED_GAINS=1` 和 `TRANSFER_LOCAL_RISK=1`，详情见[换页与路由实验](reports/FOLD.zh.md)。独立运行可用 [fold.env](configs/fold.env)。共享主干在加载模型时安装，脱离测速程序使用可参照 [5B 共享主干](configs/longlive_shared.env)和 [14B 共享主干](configs/causvid_shared.env) 中相对 `stream.env` 新增的开关。

## 线性层与第二轮稀疏实现

用 [单层回放](../bench_backbone.py) 比较共享主干和增加 cuBLASLt 的主干。需要本机 CUDA 12、g++，以及与 PyTorch 同一环境的 NVIDIA cuBLAS 和 Runtime 头文件。实验环境为 nvidia-cublas-cu12 12.8.4.1。调优的算法 ID 只在这版库的 SM80 及下述两种模型形状验证过。线性层安装在冻结模型上，首次调用时绑定权重所在设备的偏置。

```bash
run=reproduction/model_transfer/vbench_pilot/run.sh
bash "$run" --benchmark-backbone longlive /tmp/bb5.json --linear
bash "$run" --benchmark-backbone causvid /tmp/bb14.json --linear
bash "$run" --benchmark-hot longlive /tmp/vec5 --hot stream vector --cycle
bash "$run" --benchmark-hot causvid /tmp/vec14 --hot stream vector --cycle
```

`--linear` 包括 `--shared`，给对照内所有方法一起打开 `TRANSFER_LINEAR=1`。稀疏实现 `vector` 在 `fold` 上增加 `TRANSFER_VECTOR_PROBES=1` 和 `TRANSFER_VECTOR_FEATURES=1`。测速程序在同一次加载中切换稀疏开关，主干只在模型加载时安装一次。

`narrow` 加入 `TRANSFER_NARROW_STATES=1`，对 14B 的 518 页窗口单独处理最后 6 页。`ranked` 在此基础上增加 `TRANSFER_WARP_RANK=1` 和 `TRANSFER_STATE_DIV=1`，启用稳定页号排序和 Reader 状态计算优化。独立进程可分别使用 [5B 开关](configs/longlive_ranked.env) 和 [14B 开关](configs/causvid_ranked.env)。同进程切换比较方法时应使用测速入口，避免继承上一方法的选项。

```bash
run=reproduction/model_transfer/vbench_pilot/run.sh
bash "$run" --benchmark-hot longlive /tmp/ranked5 --hot stream ranked --cycle
bash "$run" --benchmark-hot causvid /tmp/ranked14 --hot stream ranked --cycle
bash "$run" --benchmark-long longlive /tmp/linear5 --hot dense stream ranked forcingkv lightforcing --linear --with-profile
```

若只比较这三个方法，可从同一目录用 `--hot stream ranked forcingkv --linear --hot-pairs` 补测。保留第一条正式计时和对应的 `.pt`，其余三条按反、反、正的顺序运行。若要重新测全部四个输入，请另选输出目录。

若主干的局部与整段计时方向不一致，可以在同一模型实例内恢复原线性层，固定稀疏实现复核。5B 的复测命令如下。

```bash
bash "$run" --benchmark-long longlive /tmp/linear5 --hot stream ranked forcingkv stream_torch --linear --hot-pairs
```

这里 `stream_torch` 和 `stream` 共用稀疏计算、KV 管理和主干其他优化。前者恢复 PyTorch 线性层，后者使用调优后的计划。切换发生在正式计时之外。三种已测方法的第一条计时沿用原记录，`stream_torch` 补测第一条。默认算法和生成入口不受影响。

## 持续负载与主干选择

[连续负载](reports/SUSTAINED.zh.md)对各组线性层依次执行正反两轮。每次调用第 7 层隔离块再回放一次第 1 层实采注意力。下列命令导出时间和位模式，可在单独终端运行 `nvidia-smi -i 1 --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw --format=csv,nounits -l 1`，将卡号换成本机实际编号，再按各轮的 t0、t1 时间戳对齐频率与温度。整段实验不打开 `--linear`。5B 另保留一组[使用该开关的整段对照](reports/LT_VIDEO.zh.md)。

```bash
run=reproduction/model_transfer/vbench_pilot/run.sh
bash "$run" --benchmark-backbone longlive /tmp/steady5.json --sustained
bash "$run" --benchmark-backbone causvid /tmp/steady14.json --sustained
```

## 共享主干上的 ranked

[单条与逐窗复测](reports/RANKED_VIDEO.zh.md)沿用本页的 shared 对照。只运行 ranked 可用下面两条命令。若复现所有方法，可按前文四方法对照另行生成参照。建议各自使用空目录。

```bash
bash "$run" --benchmark-long longlive /tmp/ranked5long --hot ranked --shared --with-profile
bash "$run" --benchmark-long causvid /tmp/ranked14long --hot ranked --shared --with-profile
```

比较接近时，对比两条提示词各两个 seed，以下命令使用空目录。若保有同卡、相同配置的第一组结果，可将其计时 JSON 和同名 latent 文件保留在对应模型子目录中复用。

```bash
bash "$run" --benchmark-long longlive /tmp/paired5 --hot forcingkv stream ranked --shared --hot-pairs
bash "$run" --benchmark-long causvid /tmp/paired14 --hot stream forcingkv ranked --shared --hot-pairs
```
