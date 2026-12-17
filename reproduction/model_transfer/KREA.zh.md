# Krea Realtime Video 14B 小规模迁移

复现最新的 18+3 逐步选层版本请用[已评分权重与加载入口](weights/krea/README.md)。下文保留首次迁移与历史对照的步骤。

独立入口 `krea.py` 仅测文本生成视频，不改变 CausVid-Plus 和 LongLive 的默认实现。

## 模型和输入

- [官方推理入口](https://github.com/krea-ai/realtime-video/blob/acf4b7b4e1a3049a0e04782e751d12203334038d/release_server.py) 对应仓库根目录下 `artifacts/model_transfer/krea/upstream`。
- [官方权重](https://huggingface.co/krea/krea-realtime-video/tree/9a2ceea280e5d584c6a28d384a9c19e38c810f8c) 下载至 `artifacts/model_transfer/krea/krea-realtime-video-14b.safetensors`。SHA-256 为 `792f6042a645e227f5d71851845dc4098a7338fec9ec55279f88ebbc3527eec7`。
- 复用同一 Wan 文本编码器的缓存嵌入，位于 `profiling/clean_forward/embeddings`。解码从 `MODEL_FOLDER/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth` 读取标准 Wan VAE。与服务端的实时流式解码分开评估。
- A100 80 GB，`causal_forcing` 环境，独立进程。无需实时服务、摄像头或网络请求。

```bash
export PYTHONPATH="$PWD:$PWD/../.tools/longlive_deps"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
python -Bu reproduction/model_transfer/krea.py inspect
python -Bu reproduction/model_transfer/krea.py pilot
python -Bu reproduction/model_transfer/krea.py evaluate
```

## 口径

832×480，BF16，3 个 latent 帧一块。两组都开启上游可选项 `keep_first_frame=True`，每块开始前将首帧与最近两帧拼接并重新计算 KV，RoPE 从 0 起算。单块 clean 的所有有效 token 相互可见，两组都用不填充的 SDPA 替代上游填充后的 FlexAttention。去噪沿用 shift 5 的五个时间点，最后一次时间 0 的去噪与历史重算分别记录。

前两个生成块及每块第 0 层为 dense。从第 3 块开始，层 1–39 的去噪使用 25 页首帧、49 页其他历史、74 页当前块，首帧全量精算，另外精算 12 页，保护 own。clean 的首帧查询看完整块，后两帧查询以首帧为锚点并精算 49 页中的 4 页。clean 不纠偏。历史摘要仅在同一块内的五步去噪间复用。

- 训练使用 forest_run / 113 的第 3 块，每个稀疏层记录一次 clean 与一个轮转去噪步的 Q64 及完整 KV，独立拟合投影、摘要、Risk 和 Reader。相同 KV 的另一块 Q64 提供 16 行探针，按合计局部 SSE 选当前页数 3–10，其余归历史。该探针不参与模块拟合。
- 每个去噪步在预选层 7、19、31 各取一头和一个 Q64，逐候选重放，按预测 x0 相对 dense 的误差变化拟合五个换页评分器。对照与干预使用相同的单头后端。该范围仅用于连通性试验，未搜索最优层。
- 验证使用 city_walk / 722，独立生成 7 块，81 帧取前 80 帧。除全片外单列第 22–80 帧，以剔除两块相同前缀。指标基于编码前的 uint8，LPIPS 用 256×384 AlexNet，PSNR 用原分辨率全局 MSE。计时仅用于观察单次运行，包含首次编译和逐块诊断。
- 标定、权重和结果均在 `artifacts/model_transfer/krea/pilot`。脚本复用已完成的阶段。更换配置时用独立目录。对照视频左侧为 dense，右侧为稀疏。


## 与 CausVid-Plus 对齐的历史窗口

用 `--history-frames 18` 将 Krea 的容量设为 18 帧历史加 3 帧当前块，共 32,760 个 KV token。选项以 latent 帧计，保留首帧及最近 17 帧。原有默认值是 3。这里对齐窗口容量和存活帧，保留 Krea 的 5 步去噪和每块开始前的历史重算。CausVid-Plus 的配置包含 9 个非零时间点，运行时去掉末尾的 0 并另做一次 clean，复用提交的 KV。

多块 clean 按官方块因果掩码分成 3 帧一组逐块执行，组内全可见，只读取同一轮重算中已写入的前缀。第一组继续对首帧查询做 dense，其余组按正常当前块查询执行，clean 不纠偏。每次重建从位置 0 开始，满窗去噪位置为 18–20。首帧之外有 419 页历史和 74 页当前，精算 49 页。满窗校准取第 7 个生成块的最后一个 clean 子块及轮转去噪步，沿用 8 档份额网格。新目录 `artifacts/model_transfer/krea/history18` 与短窗标定分开。

```bash
# 仅计算理论工作量，不需要 GPU
python -Bu reproduction/model_transfer/krea_window.py
# 单块计时，固定原试验的输入和权重
python -Bu reproduction/model_transfer/krea_window.py --measure
# 独立做长窗口标定及 5 秒成片，按需运行
python -Bu reproduction/model_transfer/krea.py pilot --history-frames 18
python -Bu reproduction/model_transfer/krea.py evaluate --history-frames 18
```

### 矩阵工作量

沿用 [long_cost.py](vbench_pilot/long_cost.py) 的补齐及高低位乘加口径，含摘要补偿。每头 Dense 为 `4 Q K × 128`，稀疏为 `ceil(Q/64) × 64 × (6 × 64 × 精算页数 × 128 + 32 × ceil(总页数/16) × (6 × 128 + 6 × 16))`。3 帧和 18 帧历史下，满窗单个去噪稀疏层的主核计算量比分别为 2.260× 和 3.643×。

| 历史帧 | 生成范围 | 去噪／clean 子块数 | Dense 自注意力 TFLOP | Ours 自注意力 TFLOP | 自注意力比 | 含主干矩阵比 |
|---:|---|---:|---:|---:|---:|---:|
| 3 | 稳态一块 | 5/1 | 197.37 | 95.81 | 2.060× | 1.130× |
| 18 | 稳态一块 | 5/6 | 1004.78 | 319.76 | 3.142× | 1.436× |
| 3 | 5 秒，7 块 | 35/6 | 1273.91 | 766.13 | 1.663× | 1.093× |
| 18 | 5 秒，7 块 | 35/21 | 3516.72 | 1394.76 | 2.521× | 1.273× |
| 3 | 30 秒，41 块 | 205/40 | 7984.39 | 4023.67 | 1.984× | 1.124× |
| 18 | 30 秒，41 块 | 205/225 | 37679.14 | 12266.73 | 3.072× | 1.415× |

全片计入前两块、第 0 层及首帧查询的 dense，按完整生成块计算。主干矩阵另计自注意力投影、交叉注意力和两层 FFN，文本 KV 每条只投影一次。没有计入摘要构造、Risk、Reader、回退、访存、归一化、时间和输入输出嵌入等。计算量比仅描述这些矩阵在相同吞吐下的加速潜力。


### 2026-12-16 真实单块对照

A100 PCIe 80GB，city_walk / 722。使用短窗 Dense 保存的 21 帧 latent 作为统一输入，模拟生成第 8 块，核对保留首帧、末尾 2 或 17 帧及每层 KV 长度。每个窗口下 Dense 和 Ours 分别预热一次再各计一次，包含历史重算、去噪、KV 更新和 CUDA 事件标记，排除模型加载与 VAE。沿用短窗 Krea 标定参数和 7、19、31 层纠偏。长窗精算 25 页首帧、16 页其他历史、33 页当前块。没有据此评价长窗画质或更改默认值。

| 历史帧 | 每块 Dense / Ours 秒 | 每块加速 | 去噪自注意力 Dense / Ours 秒 | clean 自注意力 Dense / Ours 秒 | 两段注意力合计加速 |
|---:|---:|---:|---:|---:|---:|
| 3 | 5.808 / 5.854 | 0.992× | 1.067 / 1.059 | 0.107 / 0.153 | 0.969× |
| 18 | 16.295 / 13.288 | 1.226× | 4.218 / 2.011 | 2.548 / 1.720 | 1.814× |

自注意力计时只对齐层 1–39，包含模块内部辅助工作。18 帧历史在这些层的去噪加速 2.098×，对应 3.643× 理论主核的 57.6%。合并 clean 后同范围矩阵比为 3.325×，实测兑现 54.6%。短窗单块差约 0.8%，按接近持平解读。长窗相对同窗 Dense 节省 18.5%，稀疏绝对用时约为短窗稀疏的 2.27 倍。每个窗口仅测一块，未计时完整 5 秒或 30 秒视频。

本机数据位于 `artifacts/model_transfer/krea/window_timing.json` 和 `window_theory.json`。


## 18 帧历史的增量 KV 对照及四方法评测

### 增量 KV

用 forest_run / 113 同噪声生成 9 块、105 帧。两次均为 Dense。对照每次重新计算完整历史。实验组从第 4 个生成块开始复用相同前缀，在滚窗时保留首帧、移除随后三帧、将存活 K 的时间 RoPE 向前移动三帧，再追加最新三帧的 clean KV。原始记录在 `history18/reuse`。

| 帧范围（从 1 开始） | latent MSE | LPIPS ↓ | PSNR dB ↑ |
|---|---:|---:|---:|
| 1–81，滚窗前 | 0 | 0 | 像素相同 |
| 82–93，首次滚窗 | 0.010521 | 0.034118 | 25.665 |
| 94–105，第二次滚窗 | 0.044798 | 0.102033 | 21.456 |

第二次滚窗的生成块用时从 15.224 秒降至 10.732 秒。第 7 块有训练记录写盘，第 8 块有分头标定，均未用于速度比较。上述时间只代表一组输入的单块观测。滚窗会改变最早一组内的邻帧及其后各层的可见历史，单独修正位置不会重新生成这些层的隐状态。该实验没有分离 BF16 旋转舍入和上下文改变的各自影响。

正式质量比较统一采用 `mode="exact"`。首两块全量重建，生成第 3 块时再重建一次以覆盖稀疏切换，从第 4 到第 7 块增量追加，首次滚窗及之后每次重建所有 6 个历史块。该策略在 5 秒和 30 秒分别用 7 和 211 个 clean 子块，原全重建分别为 21 和 225 个。滚窗后继续沿用旧状态的 `incremental` 只用于消融。Dense 的前缀等价性已在上述样例验证。

### 标定与评测

- 复用 Krea 的 18+3 入口。Ours 使用 forest_run / 113 的第 7 块，39 个层各一组去噪和一组 clean 输入。配额 20 页当前、29 页其他历史、25 页锚点。8 档中探针 NMSE 为 0.017704，次优 24 页当前为 0.017759。纠偏只在 7、19、31 层开启，五步分别拟合。未做层范围搜索。
- 参考轨迹生成 9 块，回放只需前 7 块。最初回放只取 7 块初始噪声，后续加噪的 RNG 序列错位。这次结果移入 `reuse/excluded_noise_mismatch`，禁止用于成片。修订后先抽取全长初始噪声再截取前 7 块，断言两块 dense 前缀与参考输出逐元素相同，队列还需 `matched_replay.json`。
- Forcing-KV 按 forest_run / 113、kitchen_cook / 557 第 8 块第 0 步的 Krea Dense Q64 和完整 K 重新分头，跳过首帧后按最近 4 帧质量阈值 0.8 划分。第 1–39 层共 1,132 个动态头和 428 个静态头。额外动态缓存为 1 帧。每次全重建时同步从当前因果前缀重建选取索引。
- LightForcing 继续使用原先的目标主干适配、短长片稀疏度日程及 21/12 帧可见上限。clean 重建的首组使用 dense，其余组按对应历史块的全局序号取稀疏度。四组共用首帧与 RoPE 管理，基线各自的窗口裁剪、精算规则和开始稀疏的位置沿用原方法。
- 使用历史 seed 701 的 38 短、13 长子集。短片 637 涉及有版权角色，改用相同维度签名中按原散列规则排序的下一个可用样本 618。四种方法使用相同替换。其余 37 条短片和 13 条长片与旧模型清单一致。每条取 80 或 480 帧。首批 732、767、718 覆盖短片成像质量、美学和整体一致性的完整三组样本，后续评分复用对应结果。
- [标定和滚窗消融](krea_reuse.py) · [生成和评分](krea_vbench.py) · [任务队列](krea_queue.sh) · [逐维汇总](krea_report.py)。输出目录为 `artifacts/model_transfer/krea/history18/vbench`。各阶段的 `main.csv` 为主表格式，`quality.zh.md` 记录逐维得分与配对胜平负。正式表使用每条视频等权均值。

```bash
# 沿用前述环境，在仓库根目录执行
python -Bu reproduction/model_transfer/krea_reuse.py
bash reproduction/model_transfer/krea_queue.sh 1
```
