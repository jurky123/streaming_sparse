# 六方法统一 sink 对比

VBench 长片 prompt 113、seed 701，30 秒，480 帧。统一完整首帧 sink、18 帧窗口及滚窗后的相对位置。LightForcing 原窗口为 12 帧，新旧差异还包括窗口和前两块的 dense 路径。

| 方法 | 原动态片段数 / 15 | 重跑 / 15 |
|---|---:|---:|
| Dense | 5 | 12 |
| Base | 6 | 3 |
| Intersection | 3 | 3 |
| Step | 5 | 3 |
| LightForcing | 15 | 11 |
| Forcing-KV | 6 | 6 |

[六路对比视频](comparison.mp4)与[逐段评分](evaluation/result.json)。样本按原配置下 LightForcing 领先幅度最大选出。评分来自六条原视频，生成脚本保留实验机路径。
