# RoPE 与滑动窗口注意力

[实验数据、训练曲线与结果导航](RESULTS.md)

[0.8B 长文外推报告——原始 RoPE、固定 ALiBi 与 YaRN，作业 194393 / 194394](rope08_extrapolation/report/README.md)

本目录归档 0.1B 和 0.8B 模型的训练、逐头测量、干预和绘图代码。各实验保留独立的训练实现及对应配置，便于核对当时使用的频率表、注意力实现和启动参数。

## 按问题查找代码

| 问题 | 主要入口 |
|---|---|
| 如何加速 0.8B 中可学习 ALiBi 的反向传播？ | [B 组说明与实测](b08_swa/) · [Triton 算子](b08_swa/continuation/train/linear_reduce.py) · [四微批复测](b08_swa/benchmark_4x.py) |
| 如何从旋转前的 Q、K 估计振幅、峰位和相位一致性？ | [0.1B 采样与统计](src/) · [0.8B 采样](rope08/collect.py) · [导出](rope08/export.py) |
| 主频怎样随局部注意力窗口变化？ | [窗口扫描](window_sweep/) · [加密扫描](dense_swa/) · [适应性分析](adaptation/) |
| 只保留部分频率、删除第 7 和 8 对或改变缩放会怎样？ | [稀疏频率](sparse_swa/) · [删除频率](drop78/) · [分开缩放](partial_scale/) |
| 比较 NoPE、固定或可学习 ALiBi 以及正余弦偏置 | [8 对 RoPE](swa16/) · [A–H 组](bias_swa/) · [逐头比较](bias_swa/top3/) |
| 在原始 0–7 频段内布置 16 对频率 | [I 组](rope16_band07/) · [频率公式](rope16_band07/train/band_grid.py) · [频率表](rope16_band07/grid.csv) |
| 训练过程中 RoPE 与 NoPE 的贡献如何变化？ | [训练轨迹](training_share/) · [早期测量](training_share/early10/) · [多种子](training_share/multiseed/) |
| 固定 Q、K 后，内积如何随相对距离变化？ | [固定位置对](pair_distance/) · [0.8B 扫距](rope08_fixed/) · [几何分析](rope_geometry/) |
| 第 2 层的前一位注意力是否影响下游前缀匹配？ | [相位干预](rope08_i0/) · [跨层检验](rope08_i0/path_test.py) · [KV3 分解](rope08_kv3/) |
| 如何检查其他头和重复样本？ | [特殊头](rope08_special/) · [逐层 Q00](rope08_q00/) · [验证集检查](val_repetition/) |

## 快速检查

在本目录运行下列命令即可查看 I 组的频率表。此步骤只依赖 Python 标准库。

```bash
python3 -B -c 'from rope16_band07.train.band_grid import LOCAL, GLOBAL; assert LOCAL[-1] == GLOBAL[7]; print(*enumerate(LOCAL), sep="\n")'
```

安装实验所用 PyTorch 和 NumPy 后，可以单独运行以下两个小模型检查。它们不提交集群作业。

```bash
(cd rope16_band07 && python3 -B check.py)
(cd rope08_i0 && python3 -B path_test.py --self-test)
```

## 训练与测量

I 组使用 6 层、12 个 Query 头、4 个 KV 头，头维度 128。第 1、2、3、5、6 层为 SWA 512，第 4 层为全局注意力。I 和 A 均无 ALiBi，均旋转 16 对，剩余 96 维为 NoPE。I 仅替换 SWA 层的角频率，取 $\theta_j=100000^{-7j/240}$，$j=0,\ldots,15$。详见 [I 组训练配置](rope16_band07/runs/I/s42/193474/recipe.json)、[A 组配置](rope16_band07/reference_A/recipe.json)、[启动脚本](rope16_band07/launch.sbatch) 和 [测量脚本](rope16_band07/probe/run.sbatch)。

逐头统计在 QK 归一化后、旋转前取二维向量，先对可见位置对平均余弦、正弦系数，再求合成振幅和相位。峰位取最小严格正值，零振幅的相位无定义。全局层和局部层使用各自的可见范围。具体实现见 [统计代码](rope16_band07/probe/export.py)。

## 运行环境与外部输入

- 训练脚本针对 Linux、Slurm、CUDA 和课程环境编写。GPU 路径用到 PyTorch、Triton、FlashAttention 等组件。部分优化实现还会使用 DeepGEMM。各目录的 `*.sbatch` 和 `train/` 为对应实验的入口。提交目录会影响文件查找和输出路径。
- 已收录数值日志、测量结果与主要图表。模型权重、分词器、语料和本地集群清单需在运行环境中另行准备。保留的 `validation_rows.csv` 只包含行索引和计数。部分分析按历史作业号查找数据，复跑时应对应到自己的输出目录。同步脚本使用原实验环境的 SSH 别名。
- `*.sha256` 用于核对脚本和依赖的原始字节。部分 0.8B 测量依赖先前生成的统计表。运行 [采样](rope08/collect.py)、[导出](rope08/export.py) 和 [汇总](rope08/overview.py) 后，将生成的 `rope.csv` 放到 `rope08_q00/data/` 和 `rope08_special/data/`，将 `peaks.csv` 放到 `rope08_special/data/`。检查自己的测量配置与原实验是否一致，再核对相应清单。
- C++ 统计模块需用支持 OpenMP 的编译器构建为对应的共享库。部分绘图脚本使用 Pillow 及 macOS 系统字体。历史窗口实验中的 `cluster_path.txt` 对应各自的运行目录，`brief_results.txt` 是本地汇总输入。
