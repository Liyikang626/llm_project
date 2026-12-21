# 0.1B 语言模型的全局注意力和时间状态

[结果总览](../../README.md) · [八组验证 CE](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/bb5be1a4361c12cc/chart) · [配置与数据版本](configs/common.json) · [Slurm 命令](configs/jobs.json)

SwanLab 项目为私有，需项目访问权限。按模型查看完整实验 [A](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/c08341c63753e1e8/chart) · [B](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/648c2d2d0262d5db/chart) · [C](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/9eb32ec7bde15092/chart) · [D](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/698fe683e6a777bb/chart) · [E](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/8f5ed5e0563a75de/chart) · [F](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/0ba52649f0dc8217/chart) · [G](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/dc671a8bdeb3238d/chart) · [H](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/4259641cd52383fb/chart)。短配方另见 [A](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/b618356cd2327ce5/chart) · [B](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/a684ab8bbdf1f302/chart) · [C](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/9882c7dfcab8b971/chart) · [D](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/0cc2a2985005082e/chart)。优化器对照见 [B-MuonH](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/de81c0b92bff0c6a/chart)。

## 配方与记录范围

基础结构为 6 层、残差宽 768、GQA 12Q/4KV、头宽 128，32 维部分 RoPE。E 有 103,478,016 个逻辑参数，其余各组为 104,657,664。每组 8 张 H100、BF16 与 FP32 主权重。模型和数据种子均为 42，ClimbMix、MegaMath-Web-Pro、SwallowCode-V2 的采样条数比为 2∶1∶1。按有效标签归一化下一 token 交叉熵，忽略 −100。

完整配方每步 32 × 16,384 个输入位置，第 382 步预热至 0.01，线性衰减至 0.00003。A–H 每组共 2,000,158,720 个输入 token、1,997,976,427 个有效目标，逐步批次校验值、有效目标数和学习率一致。每组 77 次全量验证，含初始化在内共 78 次探针。吞吐取全部训练步的中位数，排除验证、探针和写盘，受内核及节点差异影响。SwanLab 按训练步对齐，历史补传时间与实际训练时间不同。

| 配方 | 入口与启动脚本 | Slurm 作业 |
|---|---|---|
| LSM-v2 A–D，244 步 | [train_lsm_01b.py](src/train_lsm_01b.py) · [启动](submit_lsm_phase1.sbatch) | 164158 |
| LSM-v2 A–D，3,815 步 | 同上，前 500 步与续训合并为每组一条曲线 | 164279 → 164546 |
| LSM-v3 E–H，3,815 步 | [train_lsm_v3.py](src/train_lsm_v3.py) · [启动](submit_lsm_v3.sbatch) | 165195 → 166335 |
| B-MuonH | [train_b_muonh.py](src/train_b_muonh.py) · [muonh_optim.py](src/muonh_optim.py) · [启动](submit_b_muonh.sbatch) | 166714 |

## 训练记录和复现

本目录是从实际集群文件核验后整理的源码归档。SwanLab 的 git_commit 指向此归档的首个提交。各次作业使用的同名源码按内容去重。[文件摘要](TRAIN.sha256)记录归档时核验过的训练文件与原始配方。权重、训练数据、优化器状态和原始日志留在集群。

- 在课程的 llmenv 环境运行，使用 PyTorch 分布式训练、FlashAttention 3、Triton 和原 Assignment 3 优化算子。工作目录为本目录，数据为预分词的 course-llm-pretrain，版本 CB-v2-SwallowCode-v2-holdout。使用 course-qwen-tokenizer，词表大小 32,801，EOD 为 32,770。
- [短配方](configs/244/)与[完整配方](configs/3815/)分别列出每组训练设置。各组从随机初始化开始。选择对应作业的启动命令时，同时使用 jobs.json 中的 env。各套脚本在同一节点顺序执行组内模型。
- 完整配方分两段运行。第 500 步提交完成后，将第一段输出目录复制到同套续训作业的 RUN_ROOT，保留每组 recipe.json、metrics.jsonl 和完整 checkpoints 子目录。确认 latest.json 指向 500，再使用原命令续训。首段与续训须使用同一配置及进程数。复现时使用空目录，独立保留第一段断点。
- v3 的默认作业会先执行扫描检查和两步预检。B-MuonH 也单独预检两步。它们均使用独立目录，不计入正式训练。历史回放只纳入正式曲线。
- 查看 train/loss、val/loss、train/lr、train/grad_norm_before_clip、train/tokens_per_s 和 train/total_input_tokens。训练耗时取 train/total_seconds，排除评估、干预和写盘。汇总记录中 delta_vs_B 为该模型 CE 减 B 的 CE。probe/loss 来自固定样本，不能与全量验证 CE 混用。

[LSM-v2 模型](src/lsm_model.py) · [LSM-v3 模型](src/v3_model.py) · [分段扫描](src/v3_scan.py) · [v3 探针](src/v3_probes.py)
