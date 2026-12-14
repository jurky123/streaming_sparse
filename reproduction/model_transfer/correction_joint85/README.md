# 两个迁移模型的集合纠偏复验

LongLive 5B 在 GPU 0（SXM4）运行，CausVid-Plus 14B 在 GPU 1（PCIe）独立运行。14B 在加载模型前领取单独的进程锁，结果按模型分目录落盘。各方法共用各自模型已标定的摘要、Risk、Reader 和预算。两者均启用缓存打包、融合 Risk、多头 SM80、批量候选评分，均使用原缩放（TRANSFER_OWN_SCALE=0）。主会话的最高速度配置还启用了另一种缩放。

- 5B 使用原有八条训练回放，在每个留一场景折重新拟合评分器，记录单次合法换页相对不换页的步末 MSE 降幅。闭环沿用 5 个 chunk、4 个去噪步、157 帧、同输入 dense 参照，评估全片 LPIPS、滚窗前后 LPIPS 和 latent MSE。两个评分器分别在第 7 层、第 8 层、两层和原七层启用，另设关闭纠偏。开发集为 bird_flight、snow_ski × seed 821、822。开发集选好后，使用 coastal_train、glasshouse × seed 1201、1202，测两种评分器 × 原七层或选出的小子集，加关闭纠偏。
- 14B 使用本模型的 10% 预算和 42% 当前份额。4 个 chunk 下扫描 39 个单层及关闭纠偏，在 city_walk、short_721 × seed 721、722 上以 LPIPS 选择前 9 层。再在 8 个 chunk（93 帧）、bird_flight、snow_ski × seed 917、919 上检验组合开关。使用原生滚动自注意力缓存，并按 prompt 复用文本交叉注意力 KV。
- 5B 只分配 guidance_scale=1 所需的正向自注意力缓存。两模型在生成结束后释放自注意力缓存供 VAE 解码。计分与原实验相同，LPIPS 使用同输入的 dense 解码、双线性缩放至 256 × 384、AlexNet。
- 每个模型使用自己的新闭环结果。旧后端的回放标签用于训练和局部分析，目录中的旧数据链接仅包含训练输入。LPIPS 差值按同场景同 seed 的“开启减关闭”计算，负值表示改善。

在 /home/iflab/models 执行 `python streaming_sparse/artifacts/model_transfer/correction_joint85/report.py` 查看已完成的配对。14B 单独续跑可执行 `bash streaming_sparse/artifacts/model_transfer/correction_joint85/run_14b.sh`。5B 队列因外部原因退出时，在空闲 SXM4 上执行 `bash streaming_sparse/artifacts/model_transfer/correction_joint85/run.sh` 可续跑。进程锁防止本队列重复启动。
