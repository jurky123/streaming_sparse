# Krea Realtime Video 14B · 稀疏权重与正式配置

[正式评测结果](refine_v3/vbench/rankings.zh.md) · [Excel](refine_v3/vbench/Krea14B_VBench.xlsx) · [训练和选择](../../KREA_REFINE.zh.md) · [首次适配及上游依赖](../../KREA.zh.md)

## 复用已评分配置

从仓库根目录运行以下命令，仅校验文件时只需 CPU、PyTorch 和 NumPy。校验会检查 SHA-256、张量结构与有限性，并分别从原始标签和补训标签复算五步评分器。

```bash
python -B reproduction/model_transfer/krea_checkpoint.py
```

生成 latent 时，按[模型依赖说明](../../KREA.zh.md)准备 Krea 官方源码、14B 生成器、实验 Python 环境和 Wan 文本嵌入。将 `EMBEDDING` 设为包含形状 [1,512,4096] 张量的 .pt 文件。以下命令直接从本目录加载参数，无需训练缓存。5 秒和 30 秒应分别生成 7 块和 41 块，再由 Wan VAE 解码并截取前 80 帧和 480 帧。示例使用 A100 80GB。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 TRANSFER_FLEX_QUOTA=0
export PYTHONPATH="$PWD:$PWD/../.tools/longlive_deps"
python -Bu reproduction/model_transfer/krea_checkpoint.py --embedding "$EMBEDDING" --seed 701 --chunks 7 --output krea_7.pt
```

在 [krea_checkpoint.py](../../krea_checkpoint.py) 中使用 `load_scored()`，返回 Krea Runner 和逐步策略。原始 Krea、Wan VAE、文本编码器、真实 Q/K/V、训练输入与视频请单独准备。实验队列依赖原项目的 VBench 工作目录与评分环境，单条推理无需这些目录。

## 权重与选择记录

- [modules](modules) 为最终评测实际使用的稀疏权重。第 1–39 层分别存储摘要参数、Risk 系数、输出投影和补偿基。reader.pt 存储共享的 AdaptivePhi 和 LocalReader。第 0 层全 Dense。
- [policy.json](policy.json) 保存初次标定的步末评分器。文件中的 layers 是历史静态范围。**复现新成绩必须同时使用 [plan.json](calibration_v2/plan.json) 的 scopes.swap**，第 0–4 步分别开启 10/11/12、9/11/13、关闭、11、8/11/12 层。全部 40 个头，clean 不纠偏。plan.json 的 best 仅记录局部筛选结果。
- [quota.json](quota.json) 使用非锚点预算 10%，当前份额 20/49。18 帧历史加 3 帧当前，满窗精算 25 页首帧、20 页当前和 29 页其他历史。保留首帧，滚窗重新施加 RoPE，前两块全 Dense，后续采用 sparse clean，历史按 exact 模式更新。
- [frozen.json](refine_v3/frozen.json) 是正式评测选择记录。control 表示原权重与新逐步范围。四个 false 表示未换用此次补训参数，相关模块仍开启。
- [refine_v3/modules](refine_v3/modules) 和 [refine_v3/policy.json](refine_v3/policy.json) 是补训实验存档。补训 Risk 在局部验证被排除。补训摘要、Reader 以及进一步更换步末评分器的组合在两条开发视频上都未超过所选配置。krea_heads.json 属于 Forcing-KV 基线。
- SHA256SUMS 覆盖本目录的两套参数、标定配置、标签和实验结果。VBench 样本按 [ID 和 seed](refine_v3/vbench/prompt_ids.json) 对齐，基线复用原成绩。
