# llm_project

这里收录三组已完成的对照实验。前两组使用同一个 0.1B 语言模型，分别考察初始化和优化器。第三组在小型字符模型上独立干预位置与注意力权重。

![三个实验的结果。左图展示跨初始化的参数有效维数，中图比较单步和完整训练的验证损失差，右图比较两项位置干预的加和与联合效应。](experiments/overview.png)

| 研究问题 | 观测结果 | 证据范围 |
|---|---|---|
| [A · 不同初始化训练后，哪些参数的差异集中在较少方向？](experiments/seed_geometry/) | 第 100 步，全参数的估计参与比为 11.6 万。在同一批模型上排除输出头，估计变为 750 万。 | 32 个初始化，14 个共同时间点，最晚到第 2000 步 |
| [B · 单步更优的更新方向，长期训练也更好吗？](experiments/power_adamw/) | 固定倍率 5，幂次 1.5 在 42 个单步状态中有 41 个优于幂次 1。完整训练后，3 个种子的最终验证损失都更高。 | 9 个幂次 × 6 个倍率 × 3 个初始化，共 162 次完整训练 |
| [C · 拉大位置间隔和增加前缀权重能否分别解释损失上升？](experiments/rope_gap/) | 在 9 个模型上，两项干预的联合损失增幅均大于各自增幅之和。 | 3 种 RoPE 布局 × 3 个初始化，固定输入 64 字符 |

图 B 的点为三个初始化，横线为均值。左侧在第 382 步替换一次更新，右侧从头训练到第 3815 步。单步和全程的评估精度、样本量有差异。图 C 数字为联合效应与单项之和的差，按目标字符计。各实验的原始计量单位和局限见上表链接。

## SwanLab 实验记录

[liyikang24/llm_from_scratch](https://swanlab.cn/@liyikang24/llm_from_scratch/v1/zl774g/runs) 是私有项目，需要项目访问权限。以下曲线由历史日志和评估结果补传。请按训练步数（Step）对齐曲线，页面上的创建时间为补传时间。

| 汇总曲线 | 记录范围 | 建议查看的指标 |
| --- | --- | --- |
| [A · 初始化与参数有效维数](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/51240f4f24aaa047/chart) | 32 个种子，共同区间截至第 2000 步 | 对比 `PR/full` 和 `PR/without_lm_head` |
| [B · Power AdamW](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/5ee00c058eb099c6/chart) | 162 次完整训练，3 条参考轨迹的单步探测 | 查看 `compare` 中的两条损失差曲线。固定 c = 5，负值表示 p = 1.5 优于 p = 1 |
| [C · RoPE 间隔与前缀权重](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/7ef51cdb3bcc5667/chart) | 3 种布局，每种 3 个种子 | 查看 `last32_interaction`，比较三种布局的交互项 |

<details>
<summary>A · 按初始化种子查看 32 条训练曲线</summary>

种子 42–45 的原始记录延伸到第 3815 步。32 个种子的参数有效维数仅在共同的 14 个时间点上估计。

| 最后一步 | 初始化种子 |
| --- | --- |
| 3815 | [42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/0da120e126649414/chart) · [43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/2f99f01eb7e83739/chart) · [44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/740d74b461e991d8/chart) · [45](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/912ea7fb16b01ea3/chart) |
| 2000 | [46](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/9492195e33e6ec8c/chart) · [47](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/9d211505e081e69a/chart) · [48](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/1788fd927df83414/chart) · [49](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/badc91d99277f2b0/chart) |
| 2000 | [50](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/c1c186b836e86612/chart) · [51](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/5e761cdc4129e22c/chart) · [52](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/721e06e3c03f3579/chart) · [53](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/d8f90ac5da7934a0/chart) |
| 2000 | [54](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/0188f7322d0efc85/chart) · [55](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/77ab46ebc5862e1f/chart) · [56](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/3f6d6dde8747db63/chart) · [57](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/2cc57fd3d1522e8e/chart) |
| 2000 | [58](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/b0fc11bc4675749a/chart) · [59](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/11599f84031d7158/chart) · [60](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/1e56b7f6ac1a8bc5/chart) · [61](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/953f8827166d8165/chart) |
| 2000 | [62](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/9e0cfe72eaf96fd5/chart) · [63](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/d3d4917d77c5f31e/chart) · [64](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/978bf4b69dd68a41/chart) · [65](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/c6becdc40df9133a/chart) |
| 2000 | [66](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/9aef59b876482e58/chart) · [67](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/83ba0fb28b524af8/chart) · [68](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/0abad89d5ee41030/chart) · [69](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/0e757b33ea3f39ea/chart) |
| 2000 | [70](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/af3cb38f28101142/chart) · [71](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/63bb7d796cb147fe/chart) · [72](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/dccb0b1caccf061c/chart) · [73](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/2dd1ab25bd88e5d4/chart) |

</details>

<details>
<summary>B · 按幂次、倍率和种子查看 162 次完整训练与 3 条单步探测重放</summary>

每条重放从 p = 1、c = 5 的参考轨迹选取 14 个状态。单步候选更新只用于评估，后续训练沿参考轨迹继续。

| 记录类型 | 种子 42 | 种子 43 | 种子 44 |
| --- | --- | --- | --- |
| 单步探测 | [重放 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/2745f949ac0969eb/chart) | [重放 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/40fe02c932f0938c/chart) | [重放 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/29b694eb3f72197c/chart) |

下表每个链接对应一次独立的完整训练。

| 幂次 p | 倍率 c | 种子 42 | 种子 43 | 种子 44 |
| --- | --- | --- | --- | --- |
| 0.5 | 2 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/2cfd45dd7d3db5f0/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/67f142eed6d61381/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/8fbdefc3a9c58f58/chart) |
| 0.5 | 3 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/e5d9635f8f92d52e/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/f3fa4440795dccec/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/4718e68b434a2e89/chart) |
| 0.5 | 4 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/e24c6eebd6118f58/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/602dec94d30286c8/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/35c39d53900af80f/chart) |
| 0.5 | 5 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/4c61a6d208038b8f/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/f3630257543dbf9e/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/c4b742845a30cd0b/chart) |
| 0.5 | 6 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/b874691ff4b0af6c/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/ca063e311f01e0d5/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/a9ff99467b6bde1b/chart) |
| 0.5 | 8 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/92e378c0a0aa1884/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/2c770ad6acd6fcda/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/2479d13fdd5d0026/chart) |
| 0.75 | 2 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/9214e8a92b6b02bb/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/6fcba75bf7abcc72/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/4dc44f529572f787/chart) |
| 0.75 | 3 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/9a9709f69364997d/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/9ae092e97f80ebf6/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/bd93dc046d1624ce/chart) |
| 0.75 | 4 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/cc0a1c11c5ffe091/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/bc7e8fde2ad9c2eb/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/dc0530704f456800/chart) |
| 0.75 | 5 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/ef85a4f29431561e/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/d78f942c7b02a828/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/234d56b304ad3c36/chart) |
| 0.75 | 6 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/b2c439b540161afd/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/57eaceca24c48208/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/7240565b640064b7/chart) |
| 0.75 | 8 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/ab760ed81d8e1c58/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/85b6ea6bbd2cadb0/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/3de8f1652dbd7f77/chart) |
| 0.9 | 2 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/357783f7a40aa57a/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/a66c9695297d5016/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/e54711be50007a9e/chart) |
| 0.9 | 3 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/73002e0df57ef6b0/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/928ad56ee024c489/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/5357f0123e65011f/chart) |
| 0.9 | 4 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/7fee08ce1217c47c/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/94f19458b7592922/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/7e2ebbd1dd2cb235/chart) |
| 0.9 | 5 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/93f8b9e413d80a6a/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/b664dfa951af6453/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/4a403e89afad82ce/chart) |
| 0.9 | 6 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/3bd687f297ce4f04/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/017dc9060acaf8bc/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/0c3a235646f3113f/chart) |
| 0.9 | 8 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/d50d4e8f5ff79bb4/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/c56a151fa8d97667/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/55ef661da4e0ceae/chart) |
| 1 | 2 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/35a5438d886e6c09/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/a73c0ade13df8328/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/a8ac889fa9c17d18/chart) |
| 1 | 3 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/18111ca5aea88c1f/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/421065e5467d91db/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/7347677273d1d7d5/chart) |
| 1 | 4 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/029b5cf178b48c58/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/94f29f329d93080b/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/9597aee3a91df7a4/chart) |
| 1 | 5 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/9b433da22f229c12/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/9e9bf01727dc9ee9/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/58258694e6a1dc95/chart) |
| 1 | 6 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/95ca6d7105b5fbc3/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/fc5cd019eaf494af/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/567660ce6fbe877e/chart) |
| 1 | 8 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/d3e84ba4dcdbdb7b/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/e17804f390a463ff/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/7d208f689911d997/chart) |
| 1.1 | 2 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/05958db7af672ea3/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/e0804cf0cc5aaf6a/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/8d1c92b269fae27a/chart) |
| 1.1 | 3 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/889e3f070a4510f8/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/0be1c127a08d2484/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/a784becd1c3daf67/chart) |
| 1.1 | 4 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/48388c471ef8e291/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/63018139b2dd1676/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/10a7ca8ba5de9838/chart) |
| 1.1 | 5 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/148d98b31f61e7e4/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/4bba6647af29d596/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/50f401671e239bb0/chart) |
| 1.1 | 6 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/5a4a3d9c96477cea/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/27a7df2c28a7c155/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/d125aaa8a0a1c4dd/chart) |
| 1.1 | 8 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/5000c95008c44285/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/7fbdb90f25cfb083/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/7b087c32fae6d3cb/chart) |
| 1.25 | 2 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/6239fe5239bd6b35/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/c9163d6668c64bd1/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/b71e8215267b86ee/chart) |
| 1.25 | 3 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/ffab677cea9f90ff/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/1f46a8394966a9f6/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/7d32f6b11660ce37/chart) |
| 1.25 | 4 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/6c37dd5f866eed78/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/8d1e9e35293f823e/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/0f1ade11faab695c/chart) |
| 1.25 | 5 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/9506922d0c30e71f/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/8bd267456bda7593/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/de4b8fde1547b986/chart) |
| 1.25 | 6 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/85807348cb0b4f70/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/eadfadca3f2119dd/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/cef579c4481d9c9d/chart) |
| 1.25 | 8 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/b3ffa32ff7e5e1c3/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/d439181e8de5a6c4/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/fa5035be1dfdaa6f/chart) |
| 1.5 | 2 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/f842f29f0eaa0656/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/10077ca460338d5a/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/d15b56469dee29e8/chart) |
| 1.5 | 3 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/70888627ad2758ed/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/f4ecb80987d077f5/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/0867e84056c5a9a0/chart) |
| 1.5 | 4 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/b0d4d5ba4ac8e853/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/33bc32236928c6d0/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/2d2881b218507c4b/chart) |
| 1.5 | 5 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/5da521d8c4b24cb4/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/139f41cf90a1a860/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/b7cf64bf995ec2f7/chart) |
| 1.5 | 6 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/b48d2b5ebca62373/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/f792689b3c2102a3/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/ebaf8dca1ac203cd/chart) |
| 1.5 | 8 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/8405625e206ac0b5/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/5a4b8f5d84d84d65/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/dbbec34388434df3/chart) |
| 1.75 | 2 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/19ad768be4f9096e/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/17e4fb592b5a5f1e/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/80d06f255173fedf/chart) |
| 1.75 | 3 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/65dacc1f9891d08f/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/37a5dbf85d45774d/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/71d91f5bc6d8d9c3/chart) |
| 1.75 | 4 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/9d5a36d98ad8b9ac/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/2a504e10f0c5a883/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/b9d0a9435cb8875e/chart) |
| 1.75 | 5 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/78c848e7fde55a75/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/10560b5a8f3f679e/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/ea57fec7f608012f/chart) |
| 1.75 | 6 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/7a15264bcc057999/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/c5dad00275d66784/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/edbb9105cd80be09/chart) |
| 1.75 | 8 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/3339bdeb6d8e3192/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/ddc2ca67b2fcd67b/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/c507cd18040c29f5/chart) |
| 2 | 2 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/b5b87f23f416878a/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/2b171b5140091e37/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/70302c7da5238f75/chart) |
| 2 | 3 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/57d9119a02287e0d/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/0ec9b417f8e899e2/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/b593f51e60963365/chart) |
| 2 | 4 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/f732f85f9f268b29/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/fe7423a31f7a73a3/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/8a0aeb3cc813b2c4/chart) |
| 2 | 5 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/2700e784cb65ba87/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/7d0d063054107b9d/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/26826ada00768b89/chart) |
| 2 | 6 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/98c89f609aa74cc6/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/5513be4b3e4c9988/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/36bdcdcce2998c11/chart) |
| 2 | 8 | [训练 42](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/0dfc0c55c88b9c0c/chart) | [训练 43](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/8d37c8d16b8c05ab/chart) | [训练 44](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/d67e7e11a4f7f22d/chart) |

</details>

<details>
<summary>C · 按 RoPE 布局和种子查看 9 次训练及推理干预</summary>

R 表示使用 RoPE，N 表示不使用显式位置编码。训练损失为相邻评估点之间的均值，学习率按原调度公式还原。干预结果记录在第 1500 步。

| 布局（由浅到深） | 种子 13 | 种子 37 | 种子 71 |
| --- | --- | --- | --- |
| RRRR（全部四层） | [训练 13](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/cd5805434e22f53b/chart) | [训练 37](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/170a04613a42502b/chart) | [训练 71](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/64697924373295a0/chart) |
| RNNN（仅第一层） | [训练 13](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/169b4b633d113553/chart) | [训练 37](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/f2883b129000ecee/chart) | [训练 71](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/cdefabcd811b259a/chart) |
| RNRN（第一、三层） | [训练 13](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/218c46ce14ffab35/chart) | [训练 37](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/3f37f38c5aa0c424/chart) | [训练 71](https://swanlab.cn/@liyikang24/llm_from_scratch/runs/efc35f205572e29c/chart) |

</details>

## 复算结果

从仓库根目录执行以下命令。建议 Python 3.10+。A 需要 NumPy，B 和 C 的统计仅用标准库。最后一行需要 Matplotlib。

```bash
python3 experiments/seed_geometry/analyze.py
python3 experiments/power_adamw/analyze.py
python3 experiments/rope_gap/analyze.py
python3 experiments/plot_results.py
```

以上命令使用分组内积矩阵和逐次评估指标，可以在 CPU 上离线运行。A 会重新生成结果 CSV，最后一行重新生成本页的图。

## 训练与后续验证

- [0.1B 模型与训练入口](experiments/training_01b/)提供共享实现、初始化种子、优化器网格和数据格式。训练语料、权重和集群日志留在原实验环境。
- [字符模型的训练与推理干预](experiments/rope_gap/experiment.py)使用 Tiny Shakespeare，语料获取方式和校验见该实验说明。
- 后续优先验证 B 的反转出现在哪个时间尺度。可在同一训练状态下只改变一次更新，然后恢复原配方，跟踪第 1、10、100 和 500 步的配对损失差。对照组和干预组需要相同的后续批次、验证集和评估精度。

正式训练和归档流程见 [AGENTS.md](AGENTS.md)。
