# RoPE 与滑动窗口注意力实验记录

共 47 条已完成的训练轨迹，包含 46 条 0.1B 轨迹和 1 条 0.8B 轨迹。合计 190,750 步，997 个验证点。以下表格使用训练时记录的验证损失。重载权重复评可能在末几位上存在差异。

[47 条训练记录](results/all_runs.csv) · [997 个验证点](results/all_validation.csv) · [逐头数据浏览器](results/heads.html) · [文件校验清单](results/SHA256SUMS)

## 结果导航

| 问题 | 图和分析 | 数据 |
|---|---|---|
| 0.1B Partial 和 Full | [逐层表](figures/) · [频率周期](figures/rope_periods.png) | [振幅、峰位和一致性](data/summary.csv) · [未旋转维度](data/unrotated.csv) |
| 窗口变化与主频 | [主频](window_sweep/peaks.png) · [损失](window_sweep/val_loss.png) · [加密扫描](dense_swa/dense_peaks.png) | [逐头统计](window_sweep/frequencies.csv) · [复评](window_sweep/validation.csv) · [加密扫描](dense_swa/frequencies.csv) |
| 调整局部旋转对和缩放 | [稀疏化](sparse_swa/loss.png) · [停转 7、8](drop78/peak_frequencies.png) · [缩放](partial_scale/val_loss.png) | [稀疏曲线](sparse_swa/curves/all_val_loss.csv) · [移除后主频](drop78/frequencies.csv) |
| 位置偏置 | [A–H 曲线](bias_swa/report/s42/val_loss.png) · [E 组斜率](bias_swa/e_slopes/slopes.png) · [C、D、E 逐层表](bias_swa/top3/figures/) | [最终复评](bias_swa/report/s42/summary.csv) · [多种子复跑](bias_swa/report/replication.csv) · [逐头统计](bias_swa/top3/frequencies.csv) |
| I 组加密 16 对 | [对照曲线](rope16_band07/comparison.png) · [逐层表](rope16_band07/figures/) | [频率表](rope16_band07/grid.csv) · [复评](rope16_band07/validation.csv) |
| 训练中的 RoPE 与 NoPE | [全程](training_share/trajectory.png) · [早期多种子](training_share/multiseed/early.png) | [逐步](training_share/training_steps.csv) · [多种子](training_share/multiseed/steps.csv) |
| 0.8B 逐头分析 | [概览](rope08/figures/overview.png) · [QK 分解](rope08/qk_parts/parts.png) · [固定系数](rope08_fixed/atlas_visible.png) | [20 层 480 个头](rope08/data/rope.csv) · [贡献占比](rope08/qk_parts/by_head.csv) |
| 0.8B 长文外推，194393 / 194394 | [详细报告](rope08_extrapolation/report/README.md) · [三组得分](rope08_extrapolation/report/ruler_comparison.png) · [64K 答案位置](rope08_extrapolation/report/ruler_depth.png) | [逐长度得分](rope08_extrapolation/report/scores.csv) · [配对统计](rope08_extrapolation/report/paired_statistics.csv) |
| 前一位偏好与跨层前缀匹配 | [第 2 层 KV3](rope08_kv3/qk.png) · [干预分析](rope08_i0/induction/README.md) | [相位](rope08_i0/phase_test.csv) · [损失](rope08_i0/phase_loss.csv) |
| 全局层的长文外推假设 | [固定系数扫距](rope_long_context/README.md) · [停转 11、12](rope_long_context/drop1112/README.md) | [逐头结果](rope_long_context/drop1112/heads.csv) · [距离分箱](rope_long_context/drop1112/scores.csv) |
| 0.8B 逐层频率审计，194727 | [测量说明](rope08_frequency_audit/README.md) | [原始 RoPE](rope08_frequency_audit/results/original/rope.csv) · [固定 ALiBi](rope08_frequency_audit/results/fixed_alibi/rope.csv) · [YaRN 4×](rope08_frequency_audit/results/yarn4/rope.csv) |

## 使用与比较

- 下载仓库后，在浏览器中打开 `results/heads.html` 查看逐头频率。表中 i 和头编号从 0 起，层号从 1 起。每个旋转平面先平均 A、B，再计算 C 和最小严格正峰位 a。ρ 为合成振幅除以逐对振幅的均值。
- 0.1B 原始作业 33912、8 卡 Partial 对照 34639、4 卡窗口 512 的 47172 各自独立。A 是位置偏置实验的同内核对照。C 的 seed 42 复用作业 184899，与单独重训的 B 和较早的 swa16_nope 分开记录。
- C 与 E 在 seed 42 上筛选。另两个模型种子 43、44 均固定数据种子 42，E 相对 C 的重载复评损失分别低 0.001257 和 0.001272。A 与 I 在单个种子上的复评差为 −0.000749，按验证行配对的 95% 区间包含 0。
- 11、12 停转的分析使用已有权重的平均系数。尚未重训该结构，未测真实 32K 或 64K 的损失。模型权重、验证文本、原始词元、系统日志和运行环境清单保留在原环境。
- 每条曲线的横轴是原始训练步数。训练累计时间与输入量见 train/total_seconds 和 train/total_input_tokens。历史日志没有记录的种子标为 unknown。归档提交时间与原始训练时间不同。

## 完整训练记录

| 模型 | 模式 | Seed | 作业 | 步数 | 最终验证损失 | 最低验证损失 | 原始数据 |
|---|---|---:|---:|---:|---:|---:|---|
| 0.1B | A | 42 | 192297 | 3815 | 1.982972 | 1.982972 | [配置](bias_swa/runs/A/s42/192297/recipe.json) · [曲线](bias_swa/runs/A/s42/192297/train.jsonl) |
| 0.1B | B | 42 | 191712 | 3815 | 1.984871 | 1.984871 | [配置](bias_swa/runs/B/s42/191712/recipe.json) · [曲线](bias_swa/runs/B/s42/191712/train.jsonl) |
| 0.1B | C | 42 | 184899 | 3815 | 1.977707 | 1.977707 | [配置](swa16/runs/swa16_alibi/184899/recipe.json) · [曲线](swa16/runs/swa16_alibi/184899/train.jsonl) |
| 0.1B | C | 43 | 192778 | 3815 | 1.974734 | 1.974734 | [配置](bias_swa/runs/C/s43/192778/recipe.json) · [曲线](bias_swa/runs/C/s43/192778/train.jsonl) |
| 0.1B | C | 44 | 192830 | 3815 | 1.978248 | 1.978248 | [配置](bias_swa/runs/C/s44/192830/recipe.json) · [曲线](bias_swa/runs/C/s44/192830/train.jsonl) |
| 0.1B | D | 42 | 192264 | 3815 | 1.977087 | 1.977087 | [配置](bias_swa/runs/D/s42/192264/recipe.json) · [曲线](bias_swa/runs/D/s42/192264/train.jsonl) |
| 0.1B | E | 42 | 191722 | 3815 | 1.975367 | 1.975367 | [配置](bias_swa/runs/E/s42/191722/recipe.json) · [曲线](bias_swa/runs/E/s42/191722/train.jsonl) |
| 0.1B | E | 43 | 192794 | 3815 | 1.973477 | 1.973477 | [配置](bias_swa/runs/E/s43/192794/recipe.json) · [曲线](bias_swa/runs/E/s43/192794/train.jsonl) |
| 0.1B | E | 44 | 191726 | 3815 | 1.976976 | 1.976976 | [配置](bias_swa/runs/E/s44/191726/recipe.json) · [曲线](bias_swa/runs/E/s44/191726/train.jsonl) |
| 0.1B | F | 42 | 191723 | 3815 | 1.984039 | 1.984039 | [配置](bias_swa/runs/F/s42/191723/recipe.json) · [曲线](bias_swa/runs/F/s42/191723/train.jsonl) |
| 0.1B | G | 42 | 191720 | 3815 | 1.984523 | 1.984523 | [配置](bias_swa/runs/G/s42/191720/recipe.json) · [曲线](bias_swa/runs/G/s42/191720/train.jsonl) |
| 0.1B | H | 42 | 191721 | 3815 | 1.984604 | 1.984604 | [配置](bias_swa/runs/H/s42/191721/recipe.json) · [曲线](bias_swa/runs/H/s42/191721/train.jsonl) |
| 0.1B | I | 42 | 193474 | 3815 | 1.982223 | 1.982223 | [配置](rope16_band07/runs/I/s42/193474/recipe.json) · [曲线](rope16_band07/runs/I/s42/193474/train.jsonl) |
| 0.1B | full | 42 | 34641 | 3815 | 1.983782 | 1.983782 | [配置](historical_runs/full/34641/recipe.json) · [曲线](historical_runs/full/34641/train.jsonl) |
| 0.1B | nope | 42 | 34567 | 3815 | 2.317511 | 2.317511 | [配置](historical_runs/nope/34567/recipe.json) · [曲线](historical_runs/nope/34567/train.jsonl) |
| 0.1B | original | unknown | 33912 | 3815 | 1.987155 | 1.987155 | [配置](historical_runs/original/33912/recipe.json) · [曲线](historical_runs/original/33912/train.jsonl) |
| 0.1B | partial | 42 | 34639 | 3815 | 1.984474 | 1.984474 | [配置](historical_runs/partial/34639/recipe.json) · [曲线](historical_runs/partial/34639/train.jsonl) |
| 0.8B | partial08 | unknown | 34318 | 15260 | 1.474457 | 1.474457 | [配置](historical_runs/partial08/34318/recipe.json) · [曲线](historical_runs/partial08/34318/train.jsonl) |
| 0.1B | trajectory | 42 | 47172 | 3815 | 1.983749 | 1.983749 | [配置](historical_runs/trajectory/47172/recipe.json) · [曲线](historical_runs/trajectory/47172/train.jsonl) |
| 0.1B | d480 | 42 | 188319 | 3815 | 1.985016 | 1.985016 | [配置](dense_swa/runs/d480/188319/recipe.json) · [曲线](dense_swa/runs/d480/188319/train.jsonl) |
| 0.1B | d512 | 42 | 188418 | 3815 | 1.983066 | 1.983066 | [配置](dense_swa/runs/d512/188418/recipe.json) · [曲线](dense_swa/runs/d512/188418/train.jsonl) |
| 0.1B | d544 | 42 | 188420 | 3815 | 1.981897 | 1.981897 | [配置](dense_swa/runs/d544/188420/recipe.json) · [曲线](dense_swa/runs/d544/188420/train.jsonl) |
| 0.1B | r512 | 42 | 188419 | 3815 | 1.983654 | 1.983654 | [配置](dense_swa/runs/r512/188419/recipe.json) · [曲线](dense_swa/runs/r512/188419/train.jsonl) |
| 0.1B | drop78 | 42 | 187392 | 3815 | 1.986881 | 1.986881 | [配置](drop78/runs/drop78/187392/recipe.json) · [曲线](drop78/runs/drop78/187392/train.jsonl) |
| 0.1B | p16 | 42 | 187445 | 3815 | 1.987613 | 1.987613 | [配置](partial_scale/runs/p16/187445/recipe.json) · [曲线](partial_scale/runs/p16/187445/train.jsonl) |
| 0.1B | p32 | 42 | 187726 | 3815 | 1.985731 | 1.985731 | [配置](partial_scale/runs/p32/187726/recipe.json) · [曲线](partial_scale/runs/p32/187726/train.jsonl) |
| 0.1B | p64 | 42 | 187690 | 3815 | 1.985054 | 1.985054 | [配置](partial_scale/runs/p64/187690/recipe.json) · [曲线](partial_scale/runs/p64/187690/train.jsonl) |
| 0.1B | i5678_d128 | 42 | 186414 | 3815 | 2.006920 | 2.006920 | [配置](sparse_swa/runs/i5678_d128/186414/recipe.json) · [曲线](sparse_swa/runs/i5678_d128/186414/train.jsonl) |
| 0.1B | i5678_d16 | 42 | 186265 | 3815 | 1.998441 | 1.998441 | [配置](sparse_swa/runs/i5678_d16/186265/recipe.json) · [曲线](sparse_swa/runs/i5678_d16/186265/train.jsonl) |
| 0.1B | i5678_d32 | 42 | 186601 | 3815 | 2.000546 | 2.000546 | [配置](sparse_swa/runs/i5678_d32/186601/recipe.json) · [曲线](sparse_swa/runs/i5678_d32/186601/train.jsonl) |
| 0.1B | i5678_d64 | 42 | 186512 | 3815 | 2.003304 | 2.003304 | [配置](sparse_swa/runs/i5678_d64/186512/recipe.json) · [曲线](sparse_swa/runs/i5678_d64/186512/train.jsonl) |
| 0.1B | i7_d1 | 42 | 186576 | 3815 | 2.013456 | 2.013456 | [配置](sparse_swa/runs/i7_d1/186576/recipe.json) · [曲线](sparse_swa/runs/i7_d1/186576/train.jsonl) |
| 0.1B | i7_d128 | 42 | 186386 | 3815 | 2.035480 | 2.035480 | [配置](sparse_swa/runs/i7_d128/186386/recipe.json) · [曲线](sparse_swa/runs/i7_d128/186386/train.jsonl) |
| 0.1B | i7_d16 | 42 | 186495 | 3815 | 2.011225 | 2.011225 | [配置](sparse_swa/runs/i7_d16/186495/recipe.json) · [曲线](sparse_swa/runs/i7_d16/186495/train.jsonl) |
| 0.1B | i7_d2 | 42 | 186577 | 3815 | 2.014127 | 2.014127 | [配置](sparse_swa/runs/i7_d2/186577/recipe.json) · [曲线](sparse_swa/runs/i7_d2/186577/train.jsonl) |
| 0.1B | i7_d32 | 42 | 186553 | 3815 | 2.013043 | 2.013043 | [配置](sparse_swa/runs/i7_d32/186553/recipe.json) · [曲线](sparse_swa/runs/i7_d32/186553/train.jsonl) |
| 0.1B | i7_d4 | 42 | 186266 | 3815 | 2.009656 | 2.009656 | [配置](sparse_swa/runs/i7_d4/186266/recipe.json) · [曲线](sparse_swa/runs/i7_d4/186266/train.jsonl) |
| 0.1B | i7_d64 | 42 | 186452 | 3815 | 2.023762 | 2.023762 | [配置](sparse_swa/runs/i7_d64/186452/recipe.json) · [曲线](sparse_swa/runs/i7_d64/186452/train.jsonl) |
| 0.1B | i7_d8 | 42 | 186626 | 3815 | 2.010531 | 2.010531 | [配置](sparse_swa/runs/i7_d8/186626/recipe.json) · [曲线](sparse_swa/runs/i7_d8/186626/train.jsonl) |
| 0.1B | swa16_nope | 42 | 184898 | 3815 | 1.983086 | 1.983086 | [配置](swa16/runs/swa16_nope/184898/recipe.json) · [曲线](swa16/runs/swa16_nope/184898/train.jsonl) |
| 0.1B | w1024 | 42 | 187859 | 3815 | 1.981107 | 1.981107 | [配置](window_sweep/runs/w1024/187859/recipe.json) · [曲线](window_sweep/runs/w1024/187859/train.jsonl) |
| 0.1B | w128 | 42 | 187814 | 3815 | 1.992475 | 1.992475 | [配置](window_sweep/runs/w128/187814/recipe.json) · [曲线](window_sweep/runs/w128/187814/train.jsonl) |
| 0.1B | w1536 | 42 | 187860 | 3815 | 1.977430 | 1.977430 | [配置](window_sweep/runs/w1536/187860/recipe.json) · [曲线](window_sweep/runs/w1536/187860/train.jsonl) |
| 0.1B | w2048 | 42 | 187812 | 3815 | 1.978365 | 1.978365 | [配置](window_sweep/runs/w2048/187812/recipe.json) · [曲线](window_sweep/runs/w2048/187812/train.jsonl) |
| 0.1B | w256 | 42 | 187831 | 3815 | 1.988824 | 1.988824 | [配置](window_sweep/runs/w256/187831/recipe.json) · [曲线](window_sweep/runs/w256/187831/train.jsonl) |
| 0.1B | w384 | 42 | 187832 | 3815 | 1.985589 | 1.985589 | [配置](window_sweep/runs/w384/187832/recipe.json) · [曲线](window_sweep/runs/w384/187832/train.jsonl) |
| 0.1B | w768 | 42 | 187841 | 3815 | 1.981046 | 1.981046 | [配置](window_sweep/runs/w768/187841/recipe.json) · [曲线](window_sweep/runs/w768/187841/train.jsonl) |
