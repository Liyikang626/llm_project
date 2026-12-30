# 0.8B / 20 层 Cᵢ、aᵢ、ρᵢ 测量

复用队友已发布的 [`rope08/collect.py`](../rope08/collect.py)、[`rope08/export.py`](../rope08/export.py) 的采样和统计定义，以及 [`rope08/reduce.cpp`](../rope08/reduce.cpp) 的 FP64 精确滚动汇总。原脚本硬编码了原始 RoPE checkpoint 和不含偏置的手动前向；本目录增加 checkpoint 格式适配、SWA 固定 ALiBi 和 YaRN 前向，原文件不变。

本次仅做推理诊断，不训练，不改动任何 checkpoint 或 assignment-3 代码。`plan.json` 固定三个设置：原始 RoPE（36618）、SWA 全 heads 固定 ALiBi（193908），以及在 36618 同一权重上启用静态 factor=4 YaRN。YaRN 不存在单独训练的新权重，设置沿用此前 RULER 评估的 [`yarn.py`](../rope08_extrapolation/yarn.py)。

## 测量口径

- 模型 20 层，每层 24 Query heads、4 KV heads、head_dim 128。第 4/8/12/16/20 层全局注意力，其余为 SWA，允许距离 `0 <= d <= 512`。
- 与原脚本完全相同的 32 条 16384-token 验证序列，共 524288 input tokens，来源比例 2:1:1。记录验证文件校验值和原始行号。每个设置都重跑其真实前向，不能仅拿原始模型的 Q/K 换频率表。
- 每个设置输出 `20 × 24 × 16 = 7680` 条逐层、逐头、逐频率统计。全局与局部统计各自允许的全部同文档因果位置对，**不以 attention probability 加权**。
- 在 QK Norm 后、RoPE 前取坐标 `(i,i+16)`。先对位置对的有符号余弦/正弦系数 A/B 求均值，再计算 `C=hypot(mean_A,mean_B)`，`a=atan2_positive(mean_B,mean_A)/theta_i`，`rho=C/mean(hypot(A_pair,B_pair))`。a 取最小严格正峰位；零振幅时 a 和 rho 写为 `NA`。
- FP32 模型、投影、Q/K、注意力、MLP 前向，关闭 TF32；FP64 C++ reducer。GPU 数学 SDPA 按 query 分块，限制显存并严格保持打包文档边界。固定 ALiBi 只加入 SWA 层，斜率与原 24-head 表一致。
- YaRN 使用其实际角频率计算 a。表中的 C 保持队友定义的旋转前系数，另列 `C_effective=mscale^2*C` 和 `C_logit=C_effective/sqrt(128)`，避免遗漏 YaRN 的旋转子空间振幅缩放。剩余 96 个 NoPE 坐标不乘此缩放。rho 不受统一正幅度缩放影响。
- 每层的系数反映该模型完整前向产生的状态，但最后一层在取得 Q/K 后即可停止，不计算其后续输出与 LM head。原始 108 个固定位置对的 Q/K 也随每行原始统计保留，以便后续复核。

`rope.csv` 给出全部合并统计，`by_source.csv` 保留三种语料的同口径统计，`metadata.json` 记录权重 SHA256、频率、缩放、精度和可见对数。`row_*.npz` 逐序列原子保存，超时不自动重提。原始大文件保留在集群上。

## 校验与资源

正式测量前，分块注意力与独立的完整稠密 SDPA 比较，覆盖文档重置、GQA、距离 512/513、global/local 以及有/无 ALiBi。沿用队友的 reducer 稠密校验。严格加载全部 243 个权重张量，确认 792892928 个参数及 checkpoint 内的训练作业号。

一个 Slurm 作业，1 H100、8 CPU、64 GiB 内存，最长 30 分钟，GPU 资源上限 **0.5 H100 GPU·小时**，包含三个设置。全部模型计算与统计都在正式计算节点执行。

### CPU 恢复方案

作业 194706 因启动脚本命令换行错误在 1 秒内失败，未加载模型；恢复作业 194713 在排队期间取消，未占 GPU。按用户要求改用 `cpu.sbatch`，不申请任何 GPU：3 个正式计算节点，每节点 8 个 worker，每 worker 12 CPU，共 24 个 worker。每个模型分成 8 片，每片只处理 4 条固定序列，完成后精确合并全部 32 行统计。最长 24 分钟，总 CPU 核时上限 115.2 小时，内存每节点 256 GiB。`gpu` 是集群要求 CPU 正式作业使用的分区名，并不表示申请了 GPU。

CPU 前向仍是 FP32，滚动统计仍为 FP64；CPU SDPA 可使用原生优化实现，启动前与独立 math SDPA 对照。复用完全相同的权重、行索引、公式和导出函数。运行命令为 `sbatch cpu.sbatch`，诊断结果仍写入 `runs/<jobid>/`。

在已发布的对应提交中，从本目录启动：

```bash
mkdir -p logs
git rev-parse HEAD > submitted_commit.txt
sbatch launch.sbatch
```

`evaluation.sha256` 同时校验适配脚本及原始采样、参考模型、reducer、YaRN 依赖。SwanLab 在 `liyikang24/llm_from_scratch` 记录一次独立诊断 run、每个模型的行进度与耗时、最终状态及代码来源。

## 结果

作业 194727（CPU 正式节点，3 节点 × 8 worker，261 秒）完成三个设置 × 32 条序列的全部测量，结果归档在 [`results/`](results/)：

- [`results/original/`](results/original/)：原始 RoPE（36618）
- [`results/fixed_alibi/`](results/fixed_alibi/)：SWA 全 heads 固定 ALiBi（193908）
- [`results/yarn4/`](results/yarn4/)：36618 权重 + 静态 factor=4 YaRN

每个目录含 `rope.csv`（20 层 × 24 heads × 16 对 = 7680 条）、`by_source.csv`（三种语料分表）和 `metadata.json`（权重 SHA256、频率、缩放、精度、可见对数）。[`results/plan.json`](results/plan.json)、[`results/execution.json`](results/execution.json)、[`results/completed.json`](results/completed.json) 记录测量配置与 194706 / 194713 / 194723 / 194727 的作业状态；SwanLab run 为 [`5othevoq`](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/5othevoq)。原始 `row_*.npz`、日志和大体积中间产物保留在集群原处。
