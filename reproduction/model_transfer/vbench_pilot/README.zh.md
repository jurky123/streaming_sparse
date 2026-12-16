# 5B 与 14B 的 VBench 十分之一配对实验

当前 A100 的 `ours` 默认使用 [sxm_v2](hot_next/native_light/followup/RESULTS.zh.md)。同时请求多种方法时，生成程序在独立进程中加载我们的主干，比较方法使用原生主干。已有视频仍按原路径续跑和跳过，原始 VBench 分数对应切换前的实验。复现旧版生成时加 `--legacy`。长片计时用 `--hot default`，`--hot sxm` 保留上一版。

在 A100 SXM4 上，[原生主干 LightForcing 对照](hot_next/native_light/RESULTS.zh.md)只为我们的方法开启主干优化，衡量两种配置的整段速度。另有[固定优化主干的 Dense 对照](hot_next/online/RESULTS.zh.md)和 [A100 PCIe 四方法实测](hot_pcie/RESULTS.zh.md)，用于比较同一主干上的注意力开销。

早期记录包括[同卡四方法基线](long_dec12/RESULTS.zh.md)、[前四轮优化](hot_dec12/RESULTS.zh.md)、[热点续测](hot_next/RESULTS.zh.md)和[稀疏内核逐窗归因](hot_pcie/reports/SPARSE.zh.md)。优化实验以一条 30 秒输入为主，遇到计时波动时扩至两条提示词各两个 seed。热测速与下文 VBench 生成队列分开统计。

历史 Self-Forcing 五方法按每种方法 1,152 条评分。后补 Forcing-KV 覆盖共同的 seed 701 批次，共 384 条短片和 128 条长片。本轮以这 512 条为分母，选 38 条短片和 13 条长片。短片按原始维度组合做最大余数分层分配，层内以 prompt ID 的确定性散列取样。覆盖全部 16 个短片维度，每维 3–4 条。13 条长片共同评分 8 个维度。两模型四方法使用同一清单，每种方法 51 条，共 408 条独立生成视频。

各模型沿用自身的检查点、去噪步、latent 形状和 VAE，使用历史缓存中的同一 UMT5 文本嵌入。5B 输出 1280×704，14B 输出 832×480。每条视频独立设定 seed 701，取前 80 或 480 帧，以 16 fps、H.264 CRF 18 编码。按模型内配对解读分数。JSON 中的生成秒数包含首次编译等开销，只供运行诊断。

* **Dense** 使用迁移实验的原生主干、首帧锚点和 RoPE。
* **Ours** 使用每个目标模型分别标定的权重、预算、七层或九层的步末评分器和 sparse clean。前两块与第 0 层走 dense。
* **LightForcing（目标主干适配）** 使用上游稀疏度日程、两阶段 frame/block 排序，以及短片 0.88、长片 0.85 的目标稀疏度。可见窗口上限分别为 21 和 12 个 latent 帧；窗口坐标采用目标主干提供的已旋转 Q/K，首块全 dense，其余块覆盖全部层和 clean。原上游两阶段排序假定每帧恰好包含整数个 64-token 块。目标模型每帧 880、1560 个 token，按帧单独池化，末块只计算有效 token，精算 softmax 同样屏蔽无效行。沿用目标 VAE、BF16 和原生去噪步。
* **Forcing-KV（目标主干适配）** 使用上游近四帧质量比分类器，跳过首帧、阈值 0.8。独立标定用 forest_run/113 和 kitchen_cook/557 两条既有 dense teacher 轨迹，取每个稀疏层各一组 Q64、step 0，5B 为 chunk 4，14B 为 chunk 7。第 0 层沿用该基线的首帧＋最近一帧＋当前块。第 2 个块 clean 后开启分头，动态头再读上一轮 clean 选出的最低余弦相似度区域；第 1 层在动态头上算出的索引跨层共享。静态和动态头各保留一帧最近历史。**额外动态缓存固定为一帧**。5B 每块 8 帧，从 40 个等长候选 patch 取 5 个，每个 176 token；14B 每块 3 帧，从 18 个候选取 6 个，每个 260 token。目标适配从原生可见 KV 中按所选位置读出，适合比较生成质量，显存和速度不能当成上游物理压缩缓存的实测值。

评分复用 reproduction/vbench_current/score_batch.py、同一套 VBench 权重和历史预处理。长片切成 15 个两秒片段，每条视频等权。分块不连续度沿用历史 RAFT 脚本的光流前 39 大值统计。保留每项评分的期望和有效样本数。单条 smoke 的分数写在独立目录。

从 /home/iflab/models 执行下列命令。队列逐模型验证一条短片，随后分批生成、评分。重新运行同一入口可复用已经原子保存的 MP4 和评分结果。

```bash
code=streaming_sparse/reproduction/model_transfer/vbench_pilot
python "$code/manifest.py"
/home/iflab/miniconda3/envs/causal_forcing/bin/python "$code/profile_heads.py"
python -u "$code/launch_pilot.py" GPU-8df5e331-8f9a-3cdc-af30-42b94f908018
```

运行目录为 streaming_sparse/artifacts/model_transfer/vbench_seed701_tenth。prompts.json 保存抽样，两个 heads.json 保存目标头分类，videos/ 按模型、方法、时长分目录。scores/ 保存各维结果、原始明细与汇总 CSV。

## 优化后 30 秒同卡热测

见 [同卡结果和满窗分项](long_dec12/RESULTS.zh.md)、[32 条逐次计时](long_dec12/timings.csv) 和 [16 条成片校验](long_dec12/videos.csv)。分窗明细保存在 [5B 记录](long_dec12/longlive/analysis.json) 和 [14B 记录](long_dec12/causvid/analysis.json)。

从同一清单顺序选前两条长片（ID 7、1），各跑 seed 701 和 702。四个方法各用 7/701 完整热身一次，再用平衡顺序跑四组配对。5B 生成 16 个 chunk，14B 生成 41 个，对应原生 509、489 帧，按 16 fps 覆盖同一 480 帧目标。此入口只生成 latent，不做解码、裁帧、编码或 VBench 评分。用原生文本路径，计时包含模型生成过程中的文本 KV、去噪、clean 和 KV 更新。输入噪声、核对输出、清空缓存和注册测量钩子在计时外。

四种方法统一开启 RMSNorm，14B 同时开启 FP64 RoPE，5B 保留上游 RoPE。仅 Ours 的换页路径调用融合代表值重建。两条对照保留上述 VBench 适配策略。热身记录中的 `fused_invocations` 统计实际进入的融合调用。正式计时阶段关闭计数和打点。运行前将 `CUDA_VISIBLE_DEVICES` 设为同一张空闲 A100 的 UUID。

```bash
code=streaming_sparse/reproduction/model_transfer/vbench_pilot
out=streaming_sparse/artifacts/model_transfer/long_dec12
PYTHONPATH=streaming_sparse:.tools/longlive_deps /home/iflab/miniconda3/envs/causal_forcing/bin/python "$code/long_cost.py" "$out"
for model in longlive causvid; do
    bash "$code/run.sh" --benchmark-long "$model" "$out" --with-profile
    python "$code/long_results.py" "$out/$model"
done
```

`--with-profile` 在正式计时后独立重跑 7/701 的 Ours 和 Dense。只重跑分项可用 `--profile`。按 chunk 记录调用数、KV 长度、精算配额和 CUDA event 秒数。Dense 只计入 Ours 实际替换的位置。历史摘要含首帧和复用，当前摘要与拼接分列，Risk 含选页，Reader 含候选池、换页评分、合法性检查与数值回退。`reader_retry` 是 Reader 的子项。`retry` 单独计 attention 主核之后的标志检查与必要重算。记录中 `tiles` 和 `retried_tiles` 按头与 Q64 块计数。打点时间可含主机供给不足造成的流空闲，不能直接替换正式计时。

逐条结果在 `timed_*.json` 和 `paired.csv`，分项在 `profile_*.json`，耗时、速比与分窗统计在 `analysis.json`。速比取同模型 Dense 均值除以各方法均值。理论主项沿用迁移实验对齐后矩阵 FLOP 公式，逐窗以同卡 Dense 耗时乘 FLOP 比求和。零辅助耗时估算保留实测主核和回退，仅从 Ours 的均值减去分项测得的其他稀疏开销。

`long_cost.py` 单独计算四种方法全片自注意力矩阵主项，包括各自走 Dense 的位置。令 Q 为查询长度，K 为实际读取的 KV 长度，头维为 128。Dense 与 Forcing-KV 每头计算量为 4×Q×K×128，后者按位于第 0 层、静态头或动态头分别计入实际读取的历史。LightForcing 复用长片日程和 12 帧窗口，按补齐的 Q 行数与实际发射的精算块数×64 计算。Ours 每个稀疏头按补齐的 Q 行数乘以 [6×64×精算页数×128 + 32×ceil(总页数/16)×(6×128 + 6×16)]，包含高低位乘加和摘要补偿。四者均不含选页、数据搬运、换页、重算、其他 Transformer 模块和 VAE。这些数值只用于解释不同方法的工作量。

测速结束后可用 `long_verify.py` 对接原 VBench 的长片。仅 seed 701 有同输入归档。以下命令单独解码并编码已保存的 latent，逐条对比优化前后 MP4 的 SHA-256，写入各模型的 `video_check` 目录。

```bash
for model in longlive causvid; do
    PYTHONPATH=streaming_sparse:.tools/longlive_deps /home/iflab/miniconda3/envs/causal_forcing/bin/python "$code/long_verify.py" "$out/$model"
done
```
