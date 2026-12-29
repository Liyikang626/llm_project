"""Create the experiment note from completed evaluation logs and matched probes."""
import csv,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
def read(f):
    with (root/f).open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def document():
    val=read('validation.csv');o=val[0]
    hist=read('history.csv');assert len(hist)==20
    s=json.loads((root/'summary.json').read_text())
    a,i=(float(o[m]) for m in ('A','I'))
    heads=read('swa_summary.csv')
    def stats(g):return next(z for z in heads if z['group']==g and z['layer']=='SWA')
    p=stats('I');assert float(p['val_loss'])==i
    iph=[r for r in read('swa_distribution.csv') if r['group']=='I']
    assert len(iph)==16 and sum(int(r['peak_heads']) for r in iph)==60
    check=read('probe/heads.csv')
    stable=sum(int(r['same_peak_visible_common']) for r in check if r['sample']=='visible' and r['type']=='SWA')
    def block(table):
        return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in table)
    names=['全验证集','ClimbMix','MegaMath-Web-Pro','SwallowCode-v2']
    vtable=block([[name,r['rows'],f"{int(r['valid_tokens']):,}",*(f"{float(r[k]):.6f}" for k in ['A','I']),
                   f"{float(r['I_minus_A']):+.6f}",f"[{float(r['lower95']):+.6f}, {float(r['upper95']):+.6f}]",r['I_rows_lower']] for name,r in zip(names,val)])
    grid=block([[r['j'],f"{float(r['equivalent_i']):.4f}",f"{float(r['theta_I']):.9f}",f"{float(r['period_I']):.3f}",
                 f"{float(r['radians_in_512']):.4f}",f"{float(r['cycles_in_512']):.4f}",f"{float(r['theta_A']):.9f}",iph[int(r['j'])]['peak_heads']] for r in read('grid.csv')])
    ctable=block([[g,stats(g)['target_slot'],stats(g)['peak_at_theta7'],*(f"{float(stats(g)[k]):.4f}" for k in
                 ['median_C_at_theta7','median_rho_at_theta7','median_amplitude_share']),f"{float(stats(g)['val_loss']):.6f}"] for g in 'AIEDC'])
    links='　'.join(f'[第 {l} 层](figures/layer_{l}.png)' for l in range(1,7))
    early=[v for v in check if v['sample']=='visible' and v['type']=='SWA' and int(v['peak_i'])==0]
    assert [(int(v['layer']),int(v['head'])) for v in early]==[(2,0),(2,2)]
    details='、'.join(f"Q{int(v['head']):02d}（峰位 {float(v['a']):.3f}，相位一致性 {float(v['rho']):.3f}）" for v in early)
    contents=f"""# 0.1B · I 组 · 将 16 对 RoPE 频率加密到原表 0–7 区间

[损失曲线](comparison.png)　[频率表](grid.csv)　[各次验证](history.csv)　[最终复评](validation.csv)　[五组主频图](swa_peaks.png)　[前三名逐头对照](../bias_swa/top3/index.html)

I 组在独立重载后的验证损失为 **{i:.6f}**，对照 A 为 **{a:.6f}**。差值 I − A 为 **{i-a:+.6f}**。20 个配对验证点中，I 有 {s['I_wins']} 次更低。差值的配对 95% 区间包含零。只比较了一个模型种子，这 20 次观察来自同一对训练轨迹，尚不能断言优势可复现。

![A 和 I 的损失与频率](comparison.png)

## 只改五个 SWA 层的频率表

- 两组均无 ALiBi，SWA 最大距离 512。第 1、2、3、5、6 层更换频率表，第 4 层全局注意力沿用原表。两组均按 $(j,j+16)$ 旋转 16 对，其他 96 维保持普通点积，整头按 $1/\\sqrt{{128}}$ 缩放。
- A 的频率为 $\\theta_j=100000^{{-j/16}}$。I 在原编号上取 $u_j=7j/15$，对应 $\\theta'_j=100000^{{-7j/240}}$，其中 $j=0,\\ldots,15$。相邻频率比由 0.486968 变为 0.714771。最低频率在 FP32 下与 A 的 $i=7$ 完全相同，一个窗口转过 3.324834 弧度。
- 这样同时缩窄频段和减小对数频率间隔。I 的首尾两点与 A 的第 0、7 点重合，其余 14 个点重新分布。因为没有比原 $i=7$ 更低的频率，即使主频集中到边界，也无法据此确定无约束的最优频率。

| j | 原表坐标 u | I 角频率 | 周期（token） | 窗口弧度 | 窗口周期数 | A 同编号角频率 | I 中以此为主频的 SWA 头数 |
|---:|---:|---:|---:|---:|---:|---:|---:|
{grid}

## 完整验证集复评

分别重载最终权重，逐行核对验证文件指纹、数据来源、顺序和有效目标数，按总负对数似然除以有效目标数计算。I − A 为负表示 I 损失更低。区间由同来源内成对重采样验证行 10,000 次得到，只覆盖验证行抽样波动，不覆盖训练随机性。

| 来源 | 行数 | 有效目标 | A | I | I − A | 配对 95% 区间 | I 更低的行数 |
|---|---:|---:|---:|---:|---:|---|---:|
{vtable}

## 每层的 12 个头

{links}

每个头的 A 与 I 表按相同坐标对左右对照。SWA 层右侧 $j=15$ 与左侧 $j=7$ 同频，图中均用绿色短线标出。头编号相同不保证功能相同。

I 组有 {iph[15]['peak_heads']} 个 SWA 头的主频在 $j=15$，{iph[14]['peak_heads']} 个在 $j=14$，两者合计 {int(iph[15]['peak_heads'])+int(iph[14]['peak_heads'])}/60。加密后主频依旧集中在这个频段，多个相邻频率都可能成为主频。第 5 层的 12 个头中有 8 个选择了 $j=14$。

有两个 SWA 头以 $j=0$ 为主频，都在第 2 层，分别为 {details}。两者的高频分量都在距离 1 附近达峰，与 [0.8B 前一位头](../rope08_i0/induction/README.md) 的特征相似。尚未对 I 组做注意力与下游预测干预，不能由此直接判定功能。

![五组在同一角频率轴上的主频分布](swa_peaks.png)

以下各列都在原表 $i=7$ 的角频率 0.0064938163 处统计，I 组对应编号 15。统计对象为每组 60 个 SWA 头。振幅占比先按单头的合成振幅 $C_j/\\sum_k C_k$ 计算，再取中位数，该量无法直接衡量损失贡献。E、D、C 用于展示带 ALiBi 的参考结果，I 的直接对照是 A。

| 组 | 同频编号 | 以该频率为主的头数 | 振幅中位数 | 相位一致性中位数 | 振幅占比中位数 | Val loss |
|---|---:|---:|---:|---:|---:|---:|
{ctable}

在[相同的 32 行输入](probe/validation_rows.csv)上提取 QK 归一化后、RoPE 前的向量，共 524,288 个 token。FP32 前向，FP64 累加。每个 SWA 头统计 195,817,384 个同文档因果可见位置对，含自身。全局头为 658,159,463 对。先分别平均每个二维平面的内积和有向面积，再计算合成振幅、最小严格正峰距和相位一致性。[测量定义](../bias_swa/top3/README.md) 与 E、D、C 相同。仅将统计距离限制到 0–128 时，I 组有 {stable}/60 个头的主频不变。

- [I 逐频数据](probe/frequencies.csv)　[逐头](probe/heads.csv)　[逐层](probe/by_layer.csv)　[按频率汇总](probe/distribution.csv)　[逐行矩](probe/amplitudes/I.npz)。sample=visible 为原窗口，common 限制统计距离。第 4 层两者均使用完整上下文。
- [五组逐头主频](swa_peaks.csv)　[同频对照](swa_summary.csv)　[分布](swa_distribution.csv)　[ALiBi 斜率与主频](../bias_swa/top3/slope_peaks.png)。
- 训练作业 193474，A 组复用作业 192297。4 张 H100，模型与数据种子均为 42，全局 batch 32，序列长度 16,384，3,815 步，共 2,000,158,720 个输入 token。预热 382 步，峰值学习率 0.01，终值 0.00003。局部层使用零偏置 FlexAttention，第四层使用 FA3。已逐项对照配置并检验频率端点、分层调用和无偏置路径。
- [I 的配置](runs/I/s42/193474/recipe.json)　[A 的配置](reference_A/recipe.json)　[I 复评记录](metrics/I/s42/I.json)　[A 复评记录](reference_A/A.json)　[训练代码](train/)　[提交脚本](launch.sbatch)　[检查记录](checks.log)。最终权重保留在集群 `~/projects/assignment-3/rope16_band07.9XmWCOGd/runs/I/s42/193474/final.pt`。
- CPU 测量作业 193478 由 [probe/run.sbatch](probe/run.sbatch) 执行。可在本目录依次运行 `python3 -B compare.py`、`python3 -B chart.py`、`python3 -B spectrum.py`、`python3 -B report.py` 重建对照结果。依赖同一项目下的 A、E、D、C 测量数据、NumPy、Pillow 及 macOS 字体。
"""
    (root/'README.md').write_text(contents,encoding='utf-8')
if __name__=='__main__':document()
