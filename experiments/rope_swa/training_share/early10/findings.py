"""Make the step table and derived comparisons directly from the archived measurements."""
import csv
from probe_steps import HERE,GRID,ANCHORS
def read(name):
    with (HERE/(name+'.csv')).open() as f:return list(csv.DictReader(f))
allrows=read('steps')
rows={int(r['step']):r for r in allrows if r['run']=='replay'}
old={int(r['step']):r for r in allrows if r['run']=='original47172'}
assert sorted(rows)==GRID and sorted(old)==ANCHORS
checks=read('weight_checks')
assert [int(r['step']) for r in checks if int(r['different'])==0]==[0]
gaps=read('comparison')
hdata=[r for r in read('heads') if r['run']=='replay']
groups=[('SWA 汇总','SWA_nope')]+[(f'第 {i} 层'+('（全局）' if i==4 else ''),f'L{i}_nope') for i in range(1,7)]
v=lambda t,key='SWA_nope':float(rows[t][key])
pct=lambda f:f'{float(f):.2%}'
minimum=lambda k:min(GRID,key=lambda t:v(t,k))
first=lambda k:next((t for t in GRID if v(t,k)<.5),None)
sharp=lambda k:min(range(0,400,10),key=lambda i:v(i+10,k)-v(i,k))
peak=max(GRID,key=lambda t:v(t))
low=minimum('SWA_nope')
fast=sharp('SWA_nope')
g=max(gaps,key=lambda r:abs(float(r['SWA_delta_pp'])))
d=max(gaps,key=lambda r:float(r['SWA_max_abs_layer_pp']))
assert v(60)>.5>v(70) and first('SWA_nope')==70
doc=[]
def line(s=''):doc.append(s)
line('# 0.1B Partial RoPE 的前 400 步')
line()
line('[交互查看](index.html) · [每 10 步主表](every10.csv) · [两次训练并列数据](steps.csv) · [逐层](layers.csv) · [逐头](heads.csv) · [上一次每 200 步的实验](../README.md)')
line()
line('## 变化集中在哪些步')
line()
line(f'复跑 186027 的 SWA 汇总先从 {pct(v(0))} 升至第 {peak} 步的 {pct(v(peak))}。在所有连续的整十步区间里，第 {fast}–{fast+10} 步降幅最大，下降 {(v(fast)-v(fast+10))*100:.2f} 个百分点。第 60 步为 {pct(v(60))}，第 70 步为 {pct(v(70))}。这两个采样点之间发生了从 NoPE 较大到 RoPE 较大的切换，无法仅依靠这组观测确定具体是哪一步。')
line()
line(f'第 50–100 步，SWA 平均 |R| 从 {v(50,"SWA_mean_abs_rope"):.2f} 增至 {v(100,"SWA_mean_abs_rope"):.2f}，平均 |N| 从 {v(50,"SWA_mean_abs_nope"):.2f} 降至 {v(100,"SWA_mean_abs_nope"):.2f}。这段份额下降主要来自旋转块内积增大。第 {low} 步为本次采样最低点 {pct(v(low))}，第 400 步为 {pct(v(400))}。')
line()
line('![SWA 汇总与两项内积](swa_0_400.png)')
line()
line('## 各层变化时间')
line()
line('“首次低于 50%”和“最低点”使用复跑的 45 个实测点。最大降幅只比较相邻的整十步。第 4 层全局注意力单列。')
line()
line('| 范围 | 首次低于 50% 的观测步 | 最低占比所在步 | 最低占比 | 降幅最大的 10 步 | 降幅（百分点） | 第 400 步 |')
line('|---|---:|---:|---:|---:|---:|---:|')
for name,k in groups:
    a=sharp(k);lo=minimum(k)
    line(f'| {name} | {first(k) if first(k)!=None else "—"} | {lo} | {pct(v(lo,k))} | {a}–{a+10} | {100*(v(a,k)-v(a+10,k)):.2f} | {pct(v(400,k))} |')
line()
line('在第 2、3、5、6 层，复跑的 NoPE 占比都在第 70 步首次观测到低于一半，第 1 层要到第 140 步。随后第 2、3 层继续下降，第 5、6 层在第 100 步后开始回升。')
line()
l5={(r['run'],int(r['step'])):r for r in read('layers') if r['layer']=='5'}
l5a,l5b=l5['replay',100],l5['replay',400]
line(f'以第 5 层为例，复跑的 NoPE 份额从第 100 步的 {pct(l5a["nope_share"])} 回升至第 400 步的 {pct(l5b["nope_share"])}。这期间平均 |N| 从 {float(l5a["mean_abs_nope"]):.2f} 增至 {float(l5b["mean_abs_nope"]):.2f}，平均 |R| 从 {float(l5a["mean_abs_rope"]):.2f} 变为 {float(l5b["mean_abs_rope"]):.2f}。47172 的同一层也从 {pct(old[100]["L5_nope"])} 回升至 {pct(old[400]["L5_nope"])}。后期 NoPE 占比高也可能来自训练过程中未旋转内积的增长，仅凭这个比例不足以判断训练是否充分。')
line()
line('![五个局部层和早期放大图](trajectory_0_400.png)')
line()
line('## 每层有几个头的 RoPE 绝对贡献更大')
line()
line('每个格子统计 NoPE 份额低于 50% 的查询头个数，分母为 12。判断使用未取整的占比。')
line()
line('| 步数 | 第 1 层 | 第 2 层 | 第 3 层 | 第 4 层（全局） | 第 5 层 | 第 6 层 | SWA 合计 / 60 |')
line('|---:|---:|---:|---:|---:|---:|---:|---:|')
for t in [0,25,50,60,70,80,100,130,150,200,300,382,400]:
    sub=[r for r in hdata if int(r['step'])==t]
    assert len(sub)==72
    n=[sum(float(r['nope_share'])<.5 for r in sub if int(r['layer'])==l) for l in range(1,7)]
    line('| '+' | '.join(map(str,[t,*n,sum(n)-n[3]]))+' |')
line()
line('![逐头热图，列为实测训练步数](heads_0_400.png)')
line()
line('## 复跑与已有权重如何对照')
line()
line('最早的 Assignment 3 baseline 仅有第 3815 步最终权重。此前每 200 步的曲线来自独立作业 47172。它在第 0–400 步留有 11 个权重，其中 7 个为整十步。本次用作业 186027 完整重跑这段前缀。主表是同一次复跑的 0、10、20、…、400 共 41 个点，另保留第 1、5、25、382 步。作业 47172 的观测单列，没有把两个作业拼接成一条轨迹，也未做插值。')
line()
line('两个作业使用同一份训练源码、模型和数据种子 42、4 张 H100、全局 batch 32、序列长度 16,384。保留 3815 步学习率计划，第 382 步达到 0.01，在第 400 步保存后退出。实际记录的前 400 个学习率逐项相同。两次训练只在第 200、400 步有对应的验证损失。[学习率和验证损失](schedule.csv)')
line()
line(f'逐项比较 11 对模型权重，只有初始化完全相同。第 0 步复用同权重测量。从第 1 步开始两条训练轨迹已分开，不能用复跑权重还原 47172 未保存的状态。SWA 汇总最大绝对差为 {abs(float(g["SWA_delta_pp"])):.3f} 个百分点（第 {g["step"]} 步），五个局部层中的最大逐层差为 {float(d["SWA_max_abs_layer_pp"]):.3f} 个百分点（第 {d["step"]} 步）。第 0、200、400 步的 47172 统计逐项核对过上轮存档，其余 8 个点使用原有权重补测。')
line()
line('| 步数 | 47172 NoPE | 186027 NoPE | 复跑减 47172（百分点） | 47172 验证损失 | 186027 验证损失 |')
line('|---:|---:|---:|---:|---:|---:|')
fmtloss=lambda r:f"{float(r['val_loss']):.6f}" if r['val_loss'] else '—'
for t in ANCHORS:
    line(f'| {t} | {pct(old[t]["SWA_nope"])} | {pct(v(t))} | {(v(t)-float(old[t]["SWA_nope"]))*100:+.4f} | {fmtloss(old[t])} | {fmtloss(rows[t])} |')
line()
line('## 复跑全部 45 个点')
line()
line('除带 ※ 标记的 4 个附加观测外，每 10 步一行。前 7 个比例列均为 NoPE 占比，末两列为 SWA 平均绝对内积。')
line()
line('| 步数 | SWA | 第 1 层 | 第 2 层 | 第 3 层 | 第 4 层（全局） | 第 5 层 | 第 6 层 | 平均 ⎮R⎮ | 平均 ⎮N⎮ |')
line('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for t in GRID:
    cells=[str(t)+('※' if t%10 else '')]+[pct(v(t,k)) for _,k in groups]+[f'{v(t,k):.3f}' for k in ('SWA_mean_abs_rope','SWA_mean_abs_nope')]
    line('| '+' | '.join(cells)+' |')
line()
line((HERE/'methods.md').read_text().strip())
(HERE/'README.md').write_text(chr(10).join(doc)+chr(10))
print(*doc[:15],sep=chr(10))
