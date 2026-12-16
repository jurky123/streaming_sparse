# 模型迁移实验目录

运行和分析入口放在 `reproduction/model_transfer/`。从仓库根目录运行。PyTorch 环境、上游模型和原始检查点使用本机已有安装，见[迁移说明](README.zh.md)。原始张量、成片和临时编译文件留在本机。

## 查看结果

| 任务 | 入口 |
| --- | --- |
| 5B 和 14B 的迁移、独立标定与消融 | [模型说明](README.zh.md) · [消融快照](table_dec05/snapshot/) · [迁移权重](weights/) |
| 目标模型上的四种方法及 VBench | [抽样与评分](vbench_pilot/README.zh.md) · [第一轮同卡对照](vbench_pilot/long_dec12/RESULTS.zh.md) |
| A100 默认实现 sxm_v2 | [5B 残差融合、两模型摘要池化和 14B 满窗 Risk](vbench_pilot/hot_next/native_light/followup/RESULTS.zh.md) |
| 上一版 sxm 与原生主干 LightForcing 的对照 | [两种模型的 30 秒实测](vbench_pilot/hot_next/native_light/RESULTS.zh.md) · [实验开关和复现命令](vbench_pilot/hot_next/native_light/PROTOCOL.zh.md) |
| A100 SXM4 上的在线回退、Reader 批处理和 14B 主核 | [同主干 Dense 对照与逐窗记录](vbench_pilot/hot_next/online/RESULTS.zh.md) |
| A100 PCIe 上的四种方法和逐窗归因 | [长片配对](vbench_pilot/hot_pcie/reports/RANKED_VIDEO.zh.md) · [各轮总览](vbench_pilot/hot_pcie/RESULTS.zh.md) · [复现方法](vbench_pilot/hot_pcie/PROTOCOL.zh.md) |
| Reader 乘加融合的误差诊断 | [归档结论](vbench_pilot/hot_pcie/archive/reader_fma/RESULTS.zh.md) · [逐帧记录](vbench_pilot/hot_pcie/archive/reader_fma/reader_fma.json) |

计时按显卡、片长和输入配对。比较注意力实现时固定主干。原生主干 LightForcing 对照单列，同时包含主干与注意力差异。Reader 状态的乘加融合只归档，两个隔离方案都没有接入运行时。

## 修改实现

| 内容 | 文件 |
| --- | --- |
| 流式调度、页面和保护范围 | [attention.py](attention.py) · [paging.py](paging.py) · [multihead.py](multihead.py) |
| 共享主干和稀疏路径的 CUDA 源码 | [csrc/](csrc/) · [Python 加载入口](hot_sm80.py) |
| 主干归一化、RoPE、KV 和矩阵投影 | [主干实现](transfer_backbone.py) · [投影配置](transfer_linear.py) · [模块计时](vbench_pilot/bench_backbone.py) |
| 共享注意力主核与在线回退 | [主核](../../local_experiments/video_runtime_v1/csrc/fixed15_attention.cu) · [回退](../../local_experiments/video_runtime_v1/csrc/online_retry.cuh) · [打包](packed.py) · [摘要重建与参考实现](packed_retry.py) |
| Reader 和换页 | [纠偏](multihead_correction.py) · [候选收益](swap_gain.py) · [决策](compact_policy.py) · [CUDA Graph](graph_reader.py) |
| 模块隔离、长片和逐窗计时 | [模块](vbench_pilot/bench_hot.py) · [长片及实验开关](vbench_pilot/long_benchmark.py) · [分段计时](vbench_pilot/long_profile.py) |

## 本机原始文件

统一放在仓库内 `artifacts/model_transfer/`，由仓库的 `.gitignore` 排除。跨机器复现需要的标定文件见[权重说明](README.zh.md)。本机各子目录的用途如下。

| 相对路径 | 内容 |
| --- | --- |
| `longlive/`、`causvid/` | 教师轨迹、各层采样、模块参数 |
| `kernel_inputs_dec07/` | 首层整块 Q、真实 K/V 和回放参数 |
| `correction_joint85/`、`table_dec05/` | 纠偏层与策略、消融轨迹和逐样本结果 |
| `vbench_seed701_tenth/`、`long_dec12/` | 评测清单、生成视频、评分和历史长片计时 |
| `results/native_light/` | 原生主干 LightForcing 对照、投影与缓存优化、逐条 BF16 latent 和设备采样 |
| `results/online/` | 稀疏内核长片热测、逐窗报告与 BF16 latent |
| `results/reader_fma/` | `reader_fma_30s.mp4`、逐帧质量、选页轨迹与第 29 层对照 |
| `archive/` | 历史内核实验、早期启动脚本与路径迁移清单 |
| `hot_next/` | 隔离测量、设备记录、原型和本地增量补丁，按用途分目录 |

老实验的绝对路径通过工作区的 `model_transfer_runs` 符号链接兼容。新实验直接用仓库内路径。大文件只存一份。
