# 0.8B B 组 · 可学习 ALiBi 的反向传播加速

[核心算子](continuation/train/linear_reduce.py) · [注意力接入](continuation/train/model_08b_optimized.py) · [原实现](continuation/train/kerple_packed.py) · [训练配置](recipe.json) · [四微批复测](benchmark_4x.py)

0.8B B 组的 15 个 SWA 层保留原频率表的前 8 对，按 $(i,i+16)$ 配对。每头还有 112 维普通点积。5 个全局层保留原 16 对，使用 FA3。训练时每个局部层、每个 Query 头分别学习一个斜率，共 360 个 FP32 参数。优化只改变局部层的斜率梯度计算。评估仍走原路径。

## 结果

同一张 H100 80 GB、PyTorch 2.14.0+cu130，打包长度 32,768，24 个 Query 头共享 4 个 KV 头，头维度 128。整模型对照从第 2,000 步恢复权重，使用第 2,001 步 rank 0 的数据。

| 测量内容 | 原实现 | 新实现 | 加速 |
|---|---:|---:|---:|
| 单个 SWA 层前向与反向，随机 Q、K、V 和真实文档掩码 | 80.482 ms | 9.033 ms | 8.91× |
| 完整模型单微批前向与反向 | 1.491 s | 0.427 s | 3.49× |
| 完整模型 4 个微批累计梯度 | 5.891 s | 1.635 s | 3.60× |

四微批测试各自先预热。原实现两次为 5.8902、5.8926 秒，新实现三次为 1.6255、1.6467、1.6353 秒，表中取中位数。计时包含前向、反向和梯度累积。未计入跨卡通信、优化器更新、数据加载和验证。

4 个微批的 loss 在新旧实现间逐项相同。三次新实现对照中，360 个斜率参数梯度的最大相对 L2 误差为 0.217%，第一层 Q 投影权重梯度为 0.536%。两次原实现重复运行间相应误差为 0.203% 和 0.520%。这些结果检验了单步数值一致性，无法保证后续训练轨迹逐比特一致。

## 算法

令 $d=m-n$，同一文档内仅允许 $0\le d\le512$。局部层的注意力分数为 $z_{mn}=q_m^T k_n/\sqrt{128}-s_h d$，其中 $q,k$ 已完成部分旋转，$s_h=s_{0,h}\exp(\eta_h)$。

原实现将每个位置对的梯度累加到由头号和距离索引的表项。新实现保留 FlexAttention 的前向和 Q、K、V 反向，再利用前向输出 $O$ 和逐行 logsumexp 分块重算概率 $P$。设 $G=\partial L/\partial O$，则

$$
\frac{\partial L}{\partial \eta_h}=-s_h\sum_{m,n} d\,P_{mn}\left(G_m^T V_n-G_m^T O_m\right).
$$

Triton 每个程序处理一个查询块和一个头，按文档和距离掩码过滤后，在 FP32 中先做块内归约，再合并各块结果。原偏置表的距离 1 项等于 $-s_h$，自动求导由此传回 $\eta_h$。整个过程中无需保存完整注意力矩阵。

## 验证与复测

以下命令从当前目录执行。需要带 CUDA 的 PyTorch、Triton 和 NumPy。整模型还依赖训练环境的 FlashAttention 3、DeepGEMM、TileKernels、课程数据与匹配的八分片 B08 检查点。仓库仅提供代码、配置及数据校验值。

```bash
(cd continuation && sha256sum -c training.sha256 && python -B check.py)
(cd continuation && python -B check_cuda.py)
python -B benchmark_4x.py --run "$B08_RUN" --data-root "$COURSE_DATA"
```

[GPU 数值检查](continuation/check_cuda.py) 可独立对照显式 FP32 注意力，覆盖文档边界和距离 512、513。四微批脚本读取指定检查点的下一步样本，在同一进程内测原版与优化版，不执行参数更新。

## 续训入口

[训练脚本](continuation/train/train_b08.py) 和 [Slurm 脚本](continuation/launch.sbatch) 对应第 4,000 步后切换算子的作业。目录内的 [校验清单](continuation/training.sha256) 覆盖实际运行的 27 个文件。模型种子、数据种子均为 42。总训练 15,260 步，8 卡，单卡微批为 2，累积 4 次，序列长度 16,384。

启动前在独立的 `continuation/run/` 中放置原 B08 第 4,000 步的完整状态，包括 `resume/latest.json` 和对应的 8 个分片、`recipe.json`、`init_sha256.json`、连续到该步的 `train.jsonl` 和 `bias.jsonl`。保留原始检查点作为回退副本。在有课程数据和足够内存的 CPU 作业中运行以下恢复检查。

```bash
export CUDA_VISIBLE_DEVICES="" GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1
torchrun --standalone --nproc-per-node=8 validate_switch.py continuation/run 4000
cp "restore-4000-${SLURM_JOB_ID}.json" continuation/run/recovery-check.json
```

[恢复检查](validate_switch.py) 使用同一套八进程加载逻辑，核对主权重、Muon 和 AdamW 状态、学习率与下一步的各卡样本。确认原作业已停止或配置好作业依赖后，在独立的提交终端执行 `cd continuation && sbatch launch.sbatch`。缺少完整状态或恢复凭据时，训练入口会退出。新内核也可以单独集成，无需导入这套续训流程。
