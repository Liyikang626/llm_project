# llm_project

## Assignment 3 · LSM-v2 与 LSM-v3

[八组验证曲线](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/bb5be1a4361c12cc/chart) · [训练代码、配方与复现方法](experiments/lsm/) · [全部启动命令](experiments/lsm/configs/jobs.json)

SwanLab 实验记录位于[私有项目 liyikang24/llm_from_scratch](https://swanlab.cn/@liyikang24/llm_from_scratch/v1/zl774g/runs)，需项目访问权限。曲线由训练日志补传，页面创建时间是导入时间。横轴选 Step，每条完整曲线都包含第 500 步及后续训练。

在使用 Muon + AdamW 的八组 3,815 步实验中，**分散全局头的 B 验证交叉熵最低**。与第 4 层集中使用 12 个全局头的 A 相比，B 在第 2、3、5、6 层各使用 3 个全局头，末步 CE 降低 0.011211 nat/token，训练吞吐中位数降低 34.1%。LSM-v3 中 H 最好，仍比 B 高 0.000828 nat/token。表中每个模型链接直达对应 SwanLab 训练记录。

| 模型与训练记录 | 相对对照的改动 | 500 步 CE | 末步及最佳 CE ↓ | 8 卡中位吞吐（百万 token/s） |
|---|---|---:|---:|---:|
| [A](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/c08341c63753e1e8/chart) | 原 Assignment 3 结构，本次重训 | 2.587516 | 1.983972 | 3.533 |
| [B](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/648c2d2d0262d5db/chart) | 保持全局头总数，分布到四层 | 2.578695 | **1.972761** | 2.329 |
| [C](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/9eb32ec7bde15092/chart) | 在 B 的第 2–6 层各用三个局部头的容量构建多尺度状态 | 2.600859 | 1.984187 | 1.632 |
| [D](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/698fe683e6a777bb/chart) | LSM-v2，状态差分调制查询，前层读取反馈到状态 | 2.602182 | 1.983107 | 1.584 |
| [E](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/8f5ed5e0563a75de/chart) | 保留 B 的全部头，四个混合层的 FFN 从 2,048 缩至 1,920 | 2.579356 | 1.976509 | 2.326 |
| [F](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/0ba52649f0dc8217/chart) | E 加入当步调制与读取反馈，无显式时间递推 | 2.583563 | 1.977266 | 2.108 |
| [G](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/dc671a8bdeb3238d/chart) | E 加入多尺度递推，反馈投影读取当前残差 | **2.575404** | 1.975310 | 1.973 |
| [H](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/4259641cd52383fb/chart) | 完整 LSM-v3，反馈投影读取较低层的门控头输出 | 2.580280 | 1.973589 | 1.952 |

D 比 C 低 0.001080，但比 B 高 0.010346。F、G、H 都用控制器调制全局 Q/K/V 和 FFN。H 比 F 低 0.003677，包含引入递推和改变特征读出的共同影响。H 比 G 低 0.001721，比较的是反馈输入来源。H 从第 2,000 步起连续 38 次在 E–H 中领先，B 从第 2,600 步起连续 26 次在八组中领先。每个配置仅有种子 42 的一条轨迹，连续验证点不能替代独立重复。

### 独立的 244 步短配方

短配方在第 25 步完成预热，采样顺序也随总步数变化。四组各用 127,926,272 个输入 token 和 127,786,376 个有效目标，末步均为各自最优。验证 CE 分别为 [A 3.551211](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/b618356cd2327ce5/chart)、[B 3.533774](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/a684ab8bbdf1f302/chart)、[C 3.409423](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/9882c7dfcab8b971/chart)、[D 3.496651](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/0cc2a2985005082e/chart)。这套配方的五次验证均由 C 领先。完整实验从头按 3,815 步采样，在第 500 步保存断点后继续训练。

### B 的优化器对照

[B-MuonH](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/de81c0b92bff0c6a/chart) 固定 B 的架构、数据和 3,815 步计划，比较标准 Muon 与 MatrixMuonH。48 个内部矩阵仍用动量 0.95 和 PE8，Q/K/V 按头求方向，随后整矩阵按初始 FP32 Frobenius 范数缩放更新并投回相同半径，关闭这些矩阵的权重衰减。词嵌入、输出头和归一化增益沿用 AdamW。对照包含更新尺度、半径约束和衰减三项变化。

种子 42 从头训练，逐步批次校验值、有效目标数和学习率与[原 B](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/648c2d2d0262d5db/chart)一致。MuonH 的末步 CE 为 1.970314，相对原 B 的差为 -0.002447，最后 10 个验证点的平均差为 -0.004329。第 500 步还高出 0.080584，第 1,550 步第一次领先，此后直到结束连续 47 个验证点都低于原 B。8 卡训练吞吐中位数为 2.357 百万 token/s。两个配置各跑一个种子，结果尚待跨种子复核。

### H 的状态控制器

H 在第 2、3、5、6 层各自沿 token 更新快、中、慢状态和一份中期参考，在文档边界清零。跨层传递的是同一位置的门控注意力头输出，路径为 1→2、2→3、3→5、5→6。控制器利用快与中的差分、中期参考与慢的差分和慢状态本身，调制全局 Q/K/V 和 FFN。

末步冻结 H，在固定的 8 对样本上关闭 Q 调制，探针 CE 上升 0.083777。关闭整个控制器上升 0.092750，单独切断显式读取反馈上升 0.000517。这些是对同一权重分别做干预的结果，不能相加或解释为从头训练的收益。完整训练结果见上表。
