"""Compile the main comparison tables without smoothing or interpolation."""
from report import HERE,read,SEEDS,GROUPS
from statistics import mean
turn={(int(r['seed']),r['layer']):r for r in read('turning_points.csv')}
values={(r['run'],int(r['seed']),int(r['step']),r['layer']):r for r in read('layers.csv')}
compare=read('comparison.csv')
assert len(compare)==44 and len(turn)==28
v=lambda sd,st,layer='SWA',run='prefix':float(values[run,sd,st,str(layer)]['nope_share'])
rows=[]
emit=rows.append
emit('# 0.1B Partial RoPE 的跨种子对照')
emit('[每两步的前 50 步](early.png) · [前 400 步](transition.png) · [长期对照](late.png) · [原始数值](steps.csv) · [逐头统计](heads.csv)')
emit('## 这次能复现什么')
emit('四条加密曲线的 SWA 汇总均在第 60 步高于 50%，到第 70 步低于 50%。同一条曲线中，第 2、3、5、6 层的最大十步降幅都落在同一个区间。seed 42、43 落在 60–70 步，44、45 落在 70–80 步。第 1 层的最大降幅在 120–140 步，首次观测到低于一半则在 140 或 160 步。')
emit('第 50–100 步，四次复跑的 SWA 旋转块平均绝对内积从 5.31–5.45 增长到 15.78–16.85，未旋转块从约 9.1 降到约 7.5。第 5 层在第 110 步都达到本次采样最低值，随后明显回升。到第 200 步，该层未旋转块的平均绝对内积在四次复跑中都比第 110 步更大，说明回升有来自内容项增大的贡献。第 6 层的谷底在第 100–120 步之间。')
emit('四个历史终点的 SWA 份额为 34.25%–39.44%，第 5 层终点为 43.25%–59.51%。第 5 层在第 25 步附近有的 seed 出现上冲，有的出现下探。早期变化可以持续十余步，多取点并不会让所有局部曲线都变平滑。')
emit('加密曲线为独立复跑，原始权重仅用于历史曲线与对照。与上次的 seed 42 复跑相比，第 2 层的最低观测点从 210 步变为 180 步。相同初始化不能保证训练更新逐位相同，因此应把 180–220 步看作这批样本中第 2 层谷底的大致区间。')
emit('## 前 50 步')
emit('四次复跑都保留 0、2、4、…、50 的 26 个偶数步。这里的峰值只在这些点上比较。各层纵轴按实测范围放大。')
tab=['| 初始化 seed | 初始化 NoPE | 偶数步最高值 | 峰值所在步 | 第 50 步 | 第 60 步 | 第 70 步 | 第 100 步 |',
     '|---|---:|---:|---:|---:|---:|---:|---:|']
for sd in SEEDS:
    k=int(turn[sd,'SWA']['peak_step_even_0_50'])
    tab.append(f'| {sd} | {v(sd,0):.2%} | {v(sd,k):.2%} | {k} | '+ ' | '.join(f'{v(sd,s):.2%}' for s in (50,60,70,100))+' |')
emit(chr(10).join(tab))
emit('![前 50 步](early.png)')
emit('## 到第 400 步')
emit('下表是每 10 步对比时，NoPE 份额降幅最大的区间。额外的第 1、5、25、382 步和其余偶数步不参与 10 步区间的排名。')
tab=['| 层 | seed 42 | seed 43 | seed 44 | seed 45 |','|---|---:|---:|---:|---:|']
for g in GROUPS:
    vals=[turn[sd,str(g)] for sd in SEEDS]
    tab.append('| '+('SWA' if g=='SWA' else f'第 {g} 层'+('（全局）' if g==4 else ''))+' | '+' | '.join(f"{r['largest_drop_from']}–{r['largest_drop_to']}（{float(r['drop_pp']):.2f} pp）" for r in vals)+' |')
emit(chr(10).join(tab))
tab=['| 复跑中最低的实测点 | seed 42 | seed 43 | seed 44 | seed 45 |','|---|---:|---:|---:|---:|']
for g in GROUPS:
    vals=[turn[sd,str(g)] for sd in SEEDS]
    tab.append('| '+('SWA' if g=='SWA' else f'第 {g} 层'+('（全局）' if g==4 else ''))+' | '+' | '.join(f"第 {r['min_step']} 步（{float(r['min_share']):.2%}）" for r in vals)+' |')
emit(chr(10).join(tab))
emit('![前 400 步](transition.png)')
emit('## 旧检查点与长期趋势')
emit('下表只使用各原训练作业的历史权重。第 800 步起每 400 步取一次，最后额外保留第 3815 步。历史曲线中前 400 步仅有 11 个点，稀疏采样会漏掉两个保存点之间的极值。')
tab=['| SWA 汇总 | seed 42 | seed 43 | seed 44 | seed 45 | 四次均值 |','|---|---:|---:|---:|---:|---:|']
for st in [0,25,50,100,200,300,400,600,*range(800,3601,400),3815]:
    x=[v(sd,st,run='historical') for sd in SEEDS]
    tab.append(f'| {st} | '+' | '.join(f'{p:.2%}' for p in x+[mean(x)])+' |')
emit(chr(10).join(tab))
emit('![原始历史权重](late.png)')
emit('## 复跑差异')
emit('每个初始化 seed 在自己的复跑与历史训练之间做对照。初始化的参数逐项相等，出现训练更新后，权重可能沿不同轨迹变化。下表为各自 11 个重合点上的最大绝对差。')
tab=['| seed | SWA 汇总最大差（百分点） | 单个局部层最大差（百分点） | 权重完全相同的步数 |','|---|---:|---:|---|']
for sd in SEEDS:
    cs=[r for r in compare if int(r['seed'])==sd]
    maxsw=max(abs(float(r['SWA_delta_pp'])) for r in cs)
    maxlayer=max(abs(float(r[f'L{l}_delta_pp'])) for l in (1,2,3,5,6) for r in cs)
    same=', '.join(r['step'] for r in cs if r['same_weights']=='True')
    tab.append(f'| {sd} | {maxsw:.4f} | {maxlayer:.4f} | {same} |')
emit(chr(10).join(tab))
emit((HERE/'notes.md').read_text().strip())
(HERE/'README.md').write_text((chr(10)*2).join(rows)+chr(10))
