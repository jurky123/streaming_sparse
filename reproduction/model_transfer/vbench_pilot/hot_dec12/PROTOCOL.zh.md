# 5B 与 14B 热点实验口径

2026-12-12，单张 NVIDIA A100 SXM4 80GB。沿用 [同卡长视频对照](../long_dec12/RESULTS.zh.md) 的 LongLive 2.0 5B 和 CausVid-Plus 14B，固定同一个长片 prompt 7、seed 701。每个模型使用自己的权重、预算、纠偏层和原生步数。统一使用新主干 RMSNorm、适用的 RoPE 和稀疏代表值重建优化。

自然 Page64，保留首帧精算和 RoPE 重定位，非锚点统一 10%。前两块及第 0 层走 Dense，之后启用稀疏去噪和 sparse clean。clean 不做纠偏。下表的页数按首帧、其他历史、当前块列出，层号从 0 起算。

| 模型 | 当前份额 | 首个稀疏窗口精算页 | 满窗精算页 | 各去噪步启用纠偏的层 |
| --- | ---: | --- | --- | --- |
| 5B | 37.5% | 14 + 19 + 12 | 14 + 26 + 16 | 4、5、7、8、9、12、29 |
| 14B | 42% | 25 + 11 + 8 | 25 + 28 + 21 | 6、7、8、13、18、23、26、37、38 |

使用 [long_benchmark.py](../long_benchmark.py) 的 `--hot` 模式，在仓库根目录运行以下命令。需要本地两模型、独立标定资产、换页策略和文本嵌入。每轮使用新输出目录，避免复用已有计时。

```bash
run=reproduction/model_transfer/vbench_pilot/run.sh
bash "$run" --benchmark-hot longlive /tmp/local
bash "$run" --benchmark-hot causvid /tmp/local
bash "$run" --benchmark-long longlive /tmp/hot5 --hot old new dense
bash "$run" --benchmark-long causvid /tmp/hot14 --hot old new dense
bash "$run" --benchmark-long longlive /tmp/fast5 --hot optimized --with-profile
bash "$run" --benchmark-long causvid /tmp/fast14 --hot optimized --with-profile
bash "$run" --benchmark-long longlive /tmp/tuned5 --hot tuned --with-profile
bash "$run" --benchmark-long causvid /tmp/tuned14 --hot tuned --with-profile
bash "$run" --benchmark-long longlive /tmp/fastest5 --hot fast --with-profile
bash "$run" --benchmark-long causvid /tmp/fastest14 --hot fast --with-profile
```

- `old` 对应前一轮同卡主干，`new`、`optimized`、`tuned`、`fast` 依次累加下面四组优化，`dense` 沿用相同主干。未使用 `--hot` 时保留原入口。
- [局部回放](../bench_hot.py) 使用本机 `streaming_sparse/artifacts/model_transfer/kernel_inputs_dec07/{模型}/forest_run_113/` 与 `streaming_sparse/artifacts/model_transfer/{模型}/forest_run_113/` 的 Q/K/V 捕获。它检查首次和重复调用的 Risk 分数、初选与纠偏页、主核回退标志和最终输出。长片生成直接使用模型，不依赖这份 Q/K/V 捕获。
- 先做实际张量上的模块隔离。用 CUDA event 交替调用，取预热后多次计时的中位数。第 1 层用真实完整 Q、K、V，其他层的局部回放将保存的 Q64 重复到目标长度，K、V 使用对应层的原始记录。第 29 层回退采用一次实际触发回退的完整 Reader 输入。
- 整段计时中 5B、14B 的稀疏预热分别为 5、8 个 chunk，Dense 为 3 个 chunk。正式生成完整 16、41 个 chunk。按原生 chunk 对齐到 509、489 帧的 latent，覆盖 480 帧目标。每次重置 KV 和随机数。耗时含去噪、clean、文本 KV 及历史更新，排除文本编码、VAE、视频编码和质量评分。首尾同步 CUDA，比较完整噪声和 latent 的 SHA-256。
- 另加 `--profile` 只做分项计时。CUDA event 分项和主计时分开。Reader 回退已包含在 Reader 内，单列时只用于归因。运行时通过 GPU 进程采样检查同卡竞争。
- 理论节省量使用原对照的逐窗 Dense 吞吐，按对应稀疏主项与 Dense 矩阵 FLOP 之比换算。保持这份固定参照便于前后对比。端到端兑现率为同卡 Dense 减稀疏生成时间后，除以上述理论节省量。该估计不等于 GPU 峰值利用率，也未把摘要、路由和纠偏计为零成本的可部署方案。

## 实验开关

只复测最后一轮时，执行上面两条 `--hot fast --with-profile` 命令即可。要在原有 VBench 生成入口启用同组开关，可以在运行命令的子 shell 内先执行 `source reproduction/model_transfer/vbench_pilot/hot_dec12/fast.env`。这份[环境配置](fast.env)包含主干和多头路径所需开关，不改变检查点、任务清单或输出路径。原生成入口会跳过已有成片，正式速度比较使用上面的热测入口。

[计时入口](../long_benchmark.py) 中的 `hot_switches` 为以下名称添加 `TRANSFER_` 前缀，启用时置 1。单独运行各项时，沿用 [run.sh](../run.sh) 的原有主干与稀疏开关。

| 轮次 | 开关 | 作用 |
| --- | --- | --- |
| 一 | `POOL_PROJECTED`、`TAIL8` | 复用池化特征，单独处理 14B 的 8-token 尾页 |
| 一 | `RISK_LAYOUT`、`DIRECT_LOGITS` | 调整统计量访存布局，直接把需要保留的 logits 写入 Reader 缓冲区 |
| 一 | `FALLBACK_COEFF` | 在高精度回退中复用已舍入的系数 |
| 二 | `RISK_INPUT`、`READER_FEATURES`、`WARP_READER` | 合并探针输入计算，减少 Reader 页特征和状态的读写 |
| 二 | `NATIVE_KV` | 14B 未缓存打包的层直接从原布局读取 KV，跳过必定精算的完整摘要块 |
| 二 | `TAIL_STATS`、`LATE_V` | 合并 8-token 尾页统计，摘要计算延后读取 BF16 V |
| 三 | `RISK_COLS` | 同一个 warp 沿页维读取四代表，按原加法顺序归约 16 个探针 |
| 三 | `PAIR_GAINS` | 在两组 8×16 候选中复用端点质量，每个线程块算 4×8 次换页的 FP64 收益 |
| 三 | `PRECISE_READER` | 每个 warp 重算一个 128 页分片的高精度状态，保留两个分区各自的背景和原有归约顺序 |
| 四 | `QUERY_GRID` | 相邻线程块处理同一组探针的相邻页，改善 Reader 常规状态、高精度回退和 Risk 的访存局部性 |
| 四 | `RISK_NORM` | 未启用纠偏且窗口大于 256 页时，以少量 warp 按原求和顺序计算每个探针的归一化因子 |
| 四 | `JOINT_READER` | 跨头并行生成候选收益，保留原来每 8 头一组的最终评分、有效性检查和回退 |
