# 36618 + YaRN 推理对照

复用 results/194387/data 中官方 RULER v1 的两项任务、每项32例、2K/4K/8K/16K/32K/64K。每份样本文件和每条完整prompt记录SHA256，原始数据只读。使用checkpoint36618，模型seed1234，greedy128、base模板、停止token与原评估一致。本组只做RULER，不增加训练，不修改权重。

采用固定4倍YaRN，原始长度16384，目标65536，base100000，beta_fast32/beta_slow1，extrapolation_factor1。采用原YaRN的整数截断correction range和分段线性混合。所有长度均使用同一套factor4配置，包含短文档，因此短文质量损失也会被测到。

仅原始rope_dim32的16对平面改变角频率，96个NoPE坐标不变。所有20层应用同一配置，不单独选择全局层。cos/sin乘默认attention_factor=1+0.1*ln(4)=1.1386294361，因而只在旋转子空间产生对应的幅度缩放，不额外改变整个128维QK的softmax系数。预填充和缓存解码均使用相同的FP32频率表和连续位置编号。

参考原作者实现 https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py 和 Transformers modeling_rope_utils 的partial_rotary_factor语义。本组为无额外训练的YaRN推理适配，不代表原论文经过长文微调后的模型。

本地检查覆盖标量参考公式、factor1逐位还原原RoPE、64K位置的有限值和幅度、factor4缓存与整段重算一致性。GPU作业仍先执行原生前向/缓存对照。

新增资源上限单张H100一小时（1 GPU小时），逐样本落盘，无自动重排。优先顺序通过afterany依赖放在原配对评估恢复作业之后，最多同时占一张GPU。

原配对任务194387因checkpoint元数据TorchVersion不在安全允许项而在权重加载时退出，尚未生成模型分数。现只添加已确认的TorchVersion类型，继续weights_only=True。此前三次预检/加载合计251秒，原配对恢复作业最多115分钟，因此原授权两小时累计上限保持不变。YaRN为本次单独新增的一组。
