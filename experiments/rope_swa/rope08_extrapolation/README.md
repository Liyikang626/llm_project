# 36618 与 193908 长文外推评估

单卡两小时评估，预算上限2 H100 GPU小时。基线明确改为 assignment-3 最终提交 36618，seed1234，与 ALiBi193908 的 seed42 不同。只推理，不训练，不修改任何已有 checkpoint、原训练代码或原始数据。模型模块采用队友优化提交b66884e。该提交只优化可学习斜率反向，评估保留其原生前向路径。

首轮测官方 RULER v1 的 niah_single_1 和 niah_multikey_2，两者的合成 haystack 均无需下载外部文章。使用官方 main 提交 db43f92ff634bbce1c33d1fb15858aec4bba509a 的原任务生成和 string_match_all 评分，base 模板和官方答案前缀。每项每长度32例，2K/4K/8K/16K/32K/64K，两模型完全共用样本，greedy生成至多128 tokens。共768次生成，不视作完整13任务成绩。RULER的长度预算包含生成128tokens，记录实际输入token数。

同时使用课程三个来源的完整 held-out 文档。最多每来源8篇长文，固定各篇最后512个预测目标，对4K/8K/16K/32K输入进行配对NLL评估。绝不跨文档拼接。32K只有一篇可用文档，不能给出可靠总体结论，64K自然文档不可用。

推理使用相同模块，严格加载并核对作业身份，仅映射 baseline 的 attn.gate 为 attn.g_proj。RoPE角频率、base和512局部窗口不做扩展调整。缓存保留全局K/V，局部层缓存最近512个token，位置编号在解码时连续递增。LM head只计算末尾需要的token，避免64K词表logits占用过多显存。

check.py验证原生forward、缓存解码与逐token重算一致，GPU检查还覆盖512边界。通过后才加载完整权重并评测。每条答案立即落盘，断点运行按样本ID去重。

现有llmenv缺少wonderwords、nltk和tenacity。正式启动前需在独立目录安装这些纯Python生成依赖，通过RULER_DEPS指定，避免改共享环境。无需文章下载；直接调用官方niah.py生成器，两项任务无需NLTK句子资源下载。

请求预算上限为单张H100两小时，2 H100 GPU小时，包含GPU一致性检查和数据生成。这是首轮预算上限，尚无本模型64K实测速度。超时保留已完成样本，不自动续提。不能预先保证所有长度在预算内完成。

本次GPU授权已获确认，提交前按仓库要求发布评估代码。设置RULER_DIR、ROPE08_CODE、RULER_DEPS后，从本目录提交run.sbatch。无需引入vLLM或将自定义架构转换为另一种模型。
