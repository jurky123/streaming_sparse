# 两个迁移模型的原表消融

参照 [仓库主消融表](../../../profiling/module_ablation/RESULTS.zh.md)。同一模型的所有配置、同输入 dense、局部诊断均在同一张 A100 上运行，5B 使用 SXM4，14B 使用 PCIe。两者沿用独立标定的摘要、Risk、Reader 和步末评分器。参考组使用开发集选定的 5B 七层和 14B 九层。全部采用多头 SM80、原数值缩放、历史打包缓存和融合 Risk。

| 表 | 场景与 seed | 生成与评分 |
|---|---|---|
| 主模块 | city_walk、short_721 × 721、722 | 独立生成到至少 80 帧，对前 80 帧全片评估；报告第 9 个索引起至生成末尾的 latent MSE |
| 纠偏范围 | city_walk、short_721 各 seed 722，bird_flight、snow_ski 各 seed 919 | 独立生成两种长度，分别评分 80、480 帧，latent MSE 包含全部生成 latent |
| 跨场景 | kitchen_cook、forest_run、portrait_turn、reef_fish、tennis_match × 703–706 | 各模型生成 9 个原生 chunk，比较 RGB [21,101) |
| 单头分步 | bird_flight、snow_ski、kitchen_cook × 917、919 | 480 帧，层 17 头 11，Reader，各原生去噪步单开和全开。5B 四步，14B 九步 |

两模型均按原表 16 fps 的帧数评价。生成器采用原生分辨率和完整 chunk，原生 VAE 解码后截取对应帧数。5B 的 80／480 帧分别生成 3／16 块，14B 分别生成 7／41 块。短片中 5B 只有第三块启用稀疏，14B 有五块启用。不同模型的秒数不构成同硬件加速对照。

局部误差每 64 个 Query 轮转取一行，稀疏输出与本次相同 Q/K/V 的 dense 输出比较，向下游回填 dense 输出。汇总为 SSE 之和除以 dense 能量之和。闭环计时另起一轮，从原生去噪开始，到 clean 和 KV 更新结束，同步 CUDA；排除解码、LPIPS 和局部误差检查。RGB 转 uint8，再按 256×384 计算逐帧 LPIPS-Alex；PSNR 使用原分辨率。跨场景 SSIM 沿用仓库 profiling/unified/quality.py 的 256×384 RGB、11×11 均值窗口、data_range 1。

各对照有以下对应关系。

- 完整配置的首帧锚点、RoPE、前两块 dense、第 0 层 dense 和 sparse clean 保留。关闭纠偏仅去掉换页。同一范围换 Reader 直接使用 Reader 的换页结果。
- 均值摘要对真实有效 K/V 求均值，并将细节置零。仅补偿读出换均值在原路由完成后执行。关补偿用原精算页索引，对有效 KV 重归一化；独立内核用时包含实现差异。
- 估计质量使用四代表及实际有效 token 数，先归一化页概率，再平均真实探针。全窗重排沿用平衡切分、页内分组、按来源保护首帧／历史／当前和当前 Q 同步重排；迁移模型的部分页单独成页。每次重新构造并逆置换输出。
- 自然分页与两模型基线完全相同。在两者上 10% 均为固定预算。原表的 42% 当前份额对 5B 构成从 37.5% 到 42% 的实际干预，在 14B 与基线完全相同。历史独立 Base 权重、历史物理学习分页及条件预算 LUT 没有对应的迁移资产；相关原版对比不能单独复现。跨场景开启／关闭纠偏使用各模型自己的冻结范围。
- 层 17 头 11 的补充实验只保留该头的换页，紧凑 Reader 的计时含计算其他头候选的实现开销。按步单开与全开都在该迁移模型的同组输入上重跑。

主队列以单模型运行目录中的独立 JSON 为续跑单位。按模型运行 `python streaming_sparse/artifacts/model_transfer/table_dec05/report.py longlive` 或 `causvid` 可汇总当前已完成配对。每个样本保留原始数据、局部 SSE 与能量；阶段结束后可继续使用同一目录。
