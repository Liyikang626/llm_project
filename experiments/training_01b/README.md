# 0.1B 训练配方与入口

[初始化实验](../seed_geometry/)与[逐张量 Power AdamW 扫描](../power_adamw/)共享下述模型和数据设置。这里整理了原实验的模型、内核、训练循环和网格，合并共用代码，将集群路径改为命令行参数，去掉了作业提交、临时计时测试和额外的在线统计。获取历史结果只需运行两个实验目录下的分析程序。

## 配置

| 项目 | 参数 |
|---|---|
| 模型 | 6 层，宽度 768，SwiGLU 中间宽度 2048。104,657,664 个逻辑参数，词表 32,801，输入和输出矩阵独立 |
| 注意力 | 门控 GQA，12 个 Q 头，4 个 KV 头，每头 128 维。第 4 层全局，其余层左窗口 512。每头 32 维应用 RoPE，基底 100,000 |
| 初始化 | 矩阵正态分布，标准差 0.02，RMSNorm 增益为 1。先初始化 BF16 模型，训练使用 FP32 主权重 |
| 训练 | 4 × H100，单机 NCCL。每卡每个 microbatch 2 条，累积 4 次，全局 32 条，每条 16,384 个输入位置。每步 524,288 个位置 |
| 数据 | 数据 seed 42。ClimbMix、MegaMath-Web-Pro、SwallowCode-V2 的采样条数比为 2∶1∶1。EOD 为 32770，忽略 EOD 位置的预测目标。按有效目标数计算平均交叉熵 |
| 学习率 | 3815 步计划，前 382 步线性预热到 0.01，之后线性衰减到 0.00003。全局梯度范数裁剪到 1 |
| Muon | 48 个内部矩阵，moonlight-pe8，动量 0.95，衰减 0.1。Q、K、V 按头处理 |
| AdamW | 嵌入、输出头、25 个归一化增益。β 为 0.9、0.95，ε 为 1e−8。仅输出头衰减 0.1，所有衰减使用基础学习率 |

## 环境与数据

入口依赖 PyTorch、NumPy、CUDA、NCCL、Triton、FlashAttention 3 的 flash_attn_interface、DeepGEMM 和 tile_kernels.quant。H100 路径需要与环境匹配的内核。实际训练采用的预分词语料和精确 tokenizer 版本没有随本次归档分发。FP32 逻辑初值、特定批次和完整数据流的 SHA-256 记录见 [fingerprints.json](fingerprints.json)。Power 扫描在初值或数据指纹不匹配时停止，环境差异仍可能影响轨迹。

数据根目录下，每个来源的训练文件为 `<来源>/train/part-*.bin`，验证文件为 `val/<来源>.bin`。来源名称依次是 `climbmix`、`megamath-web-pro`、`swallowcode-v2`。使用小端 uint16 token，验证文件分别有 128、64、64 行，每行 16,385 个 token。详见 [data.py](src/data.py) 和 [val_data.py](src/val_data.py)。

## 已用配置的单次运行示例

以下示例在本目录执行。正式训练按仓库 [AGENTS.md](../../AGENTS.md) 先确认并记录实验。训练入口只写本地文件，不会自行创建远程作业或跟踪服务。设定 DATA_ROOT 和 RUN_ROOT 后，使用新的输出目录。不要用 Python 的 -O 选项关闭断言。

```bash
# 32 次独立运行使用 42 到 73，保留计划中的前 2000 步
torchrun --standalone --nproc_per_node=4 train_seeds.py \
  --data-root "${DATA_ROOT:?}" --seed 42 --output-dir "${RUN_ROOT:?}/seed42"

# 网格下标 45 对应 p=1、c=5、seed=42，39 对应 p=1.5、c=5、seed=42
torchrun --standalone --nproc_per_node=4 train_power.py \
  --index 45 --data-root "${DATA_ROOT:?}" \
  --initial "${RUN_ROOT:?}"/seed42/*_step000000.pt --output-dir "${RUN_ROOT:?}/power45"
```

- `train_seeds.py` 默认保存第 0 到 2000 步中的 17 个时点。仅需初值时可加 `--init-only`。原 42 到 45 号种子的归档分析使用其中 14 个共同观测点。把计划改成 2000 步会同时改变预热与抽样序列。
- `train_power.py` 读取 [grid.json](grid.json) 中从 0 开始的下标。每次从对应初值训练 3815 步并记录 22 个验证点。运行目录中 steps.jsonl 的 val 字段对应训练曲线。倍率仅乘 AdamW 自适应项。种子实验采用标准更新，等价于 p=1、c=1，这一组合不在 162 次网格中。
- 原单步对照还用到了中间状态下的 FP32 前向。此训练入口覆盖全程网格，单步统计和样本构造见 [power_adamw](../power_adamw/)。
