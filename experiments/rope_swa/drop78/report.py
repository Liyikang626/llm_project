"""Generate a concise results report from the validated CSVs."""
import json
import numpy as np
from summarize import ROOT as R, read

def within_window():
    """Scan a fixed set of averaged coefficients, not E[score | distance]."""
    import csv
    from collections import defaultdict
    groups=defaultdict(list)
    for row in read(R/'frequencies.csv'):
        if row['layer']!='4':
            groups[row['model'],row['layer'],row['head']].append(row)
    x=np.arange(513)
    heads=[]
    for (model,l,h),rows in groups.items():
        i0=9 if model=='drop78' else 7
        z=[]
        for r in rows:
            t=x*float(r['theta'])
            z.append((float(r['A'])*np.cos(t)+float(r['B'])*np.sin(t))/np.sqrt(128))
        z=np.asarray(z)
        j=next(j for j,r in enumerate(rows) if int(r['i'])==i0)
        k=int(np.argmax(np.ptp(z,axis=1)))
        heads.append(dict(model=model,layer=l,head=h,focus_i=i0,C=float(rows[j]['C']),
                          logit_at_0=z[j,0],logit_at_512=z[j,-1],span=np.ptp(z[j]),
                          decreasing=int(np.all(np.diff(z[j])<0)),max_span_i=int(rows[k]['i']),
                          max_span=np.ptp(z[k])))
    assert len(groups)==180
    with (R/'window.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(heads[0]))
        w.writeheader()
        w.writerows(heads)
    return heads

def main():
    val={u['model']:u for u in read(R/'validation.csv')}
    paired={(u['model'],u['reference']):u for u in read(R/'paired.csv') if u['source']=='all'}
    hist=read(R/'history.csv')
    layers={(u['model'],u['layer']):u for u in read(R/'layers.csv')}
    s=[]
    def add(paragraph=''):s.append(paragraph)
    names={'baseline':'原始 Partial','partial47172':'配套 Partial 47172','drop78':'去掉 7、8 后重训',
           'partial47172_frozen78':'配套权重直接关闭','baseline_frozen78':'原始权重直接关闭'}
    def compare(m,r):
        q=paired[m,r]
        return f"{float(q['delta']):+.6f} | [{float(q['low95']):+.6f}, {float(q['high95']):+.6f}] | {q['rows_lower']} / 256"
    add('# 0.1B 实验 · 把 SWA 的 i = 7、8 转入 NoPE')
    add('[验证损失图](val_loss.png) · [逐头交互表](index.html) · [振幅峰值分布](peak_frequencies.png) · [20 个模型的完整曲线](all_val_loss.png) · [交互曲线](all_val_loss.html)')
    def explain(r):
        u=float(paired['drop78',r]['delta'])
        return '比'+names[r]+(' 高' if u>0 else ' 低')+f' {abs(u):.6f}'
    add(f"重训模型的最终验证损失为 **{float(val['drop78']['val_loss']):.6f}**，{explain('baseline')}，{explain('partial47172')}。配套模型和重训模型都使用四张 H100，训练步数、全局批量、初始化种子和数据种子一致。对照权重分别重载，训练日志和重载结果分表保留。")
    add('## 两种问题分开测量')
    add('1. **直接关闭**。加载原始或配套 Partial，冻结所有参数，只把局部层 i = 7、8 的旋转改为恒等变换，然后跑完整前向。这个实验看已有模型依赖这两对频率的程度。\n2. **从头重训**。从初始化开始在同一位置使用恒等变换，训练 3815 步。这项比较检验模型在相同训练预算下能否适应改变。')
    add('## 完整验证集')
    add('统一重载后，按 4,189,795 个有效目标加权求负对数似然，单位为 nats/token，越低越好。ClimbMix 有 128 行，MegaMath-Web-Pro 和 SwallowCode-v2 各有 64 行。')
    add('| 配置 | 总损失 | ClimbMix | MegaMath | SwallowCode |')
    add('|---|---:|---:|---:|---:|')
    for m in names:
        add('| '+names[m]+' | '+' | '.join(f'{float(val[m][k]):.6f}' for k in ('val_loss','climbmix','megamath','swallowcode'))+' |')
    add('差值为左侧减右侧，负数表示损失下降。每次在三个来源内部有放回抽取完整验证行，各模型使用同一组行索引。保留来源行数与 token 加权方式，重复 10,000 次。')
    add('| 左侧 | 右侧 | 损失差 | 配对 95% 区间 | 左侧更低的行数 |')
    add('|---|---|---:|---:|---:|')
    for m,r in paired:
        add('| '+names[m]+' | '+names[r]+' | '+compare(m,r)+' |')
    add('所有置信区间只反映固定权重下的验证行抽样波动。新配置只跑了一个训练种子，无法用这些区间判断跨训练种子能否稳定复现。不同训练即便模型头号相同，功能也未必相同。')
    add('![训练、复评与冻结权重对照](val_loss.png)')
    add(f"20 个实测验证点中，新模型有 {sum(float(r['delta_vs_baseline'])<0 for r in hist)} 次低于原始 Partial，有 {sum(float(r['delta_vs_partial47172'])<0 for r in hist)} 次低于配套 Partial。图中训练轨迹按真实步数连接，冻结权重只测终点。原始日志与逐行复评的归约方式不同，可能产生微小数值差别。")
    add('[最终复评](validation.csv) · [逐行损失](metrics/) · [配对区间与分来源差值](paired.csv) · [20 个验证点](history.csv) · [合并全部模型](all_val_loss.csv)')
    add('## 六张逐头图')
    add('原始 Partial 有 **55/60** 个 SWA 头的最大振幅落在 i = 7。移除 i = 7、8 并重训后，**57/60** 个头的最大振幅落在 i = 9，余下三个头全部落在 i = 10，恰好是共用 KV 0 的第 5 层 Q00、Q01 和 Q02。第 2 层全部 12 个头都以 i = 9 为最大项。')
    add('三列对应连续三个查询头，共用一个 KV 头。每个面板对齐原始 Partial、配套 Partial、去掉 7 和 8 后重训的模型。黄色行标记转入 NoPE 的两对，新增四维逐项单列。下表按每个头的合成振幅最大项计票，列出每层得票最多的频率和票数。第 4 层为全局层，单列，不参与 SWA 总计。')
    add('| 层 | 原始 Partial | 配套 Partial | 去掉 7、8 重训 | 高清图片 |')
    add('|---|---|---|---|---|')
    def winner(r):
        counts=[int(r['heads_peak_'+str(j)]) for j in range(16)]
        return 'i = '+', '.join(str(i) for i,q in enumerate(counts) if q==max(counts))+'（'+str(max(counts))+' 头）'
    for l in ['1','2','3','4','5','6','SWA']:
        label=('SWA 合计' if l=='SWA' else l+(' · 全局' if l=='4' else ' · 局部'))
        link='[分布图](peak_frequencies.png)' if l=='SWA' else '[第 '+l+' 层](figures/layer_'+l+'.png)'
        add('| '+label+' | '+' | '.join(winner(layers[m,l]) for m in ['baseline','partial47172','drop78'])+' | '+link+' |')
    add('![各频率胜出的头数](peak_frequencies.png)')
    add('只有 60 个局部查询头参与合计。相同频率编号使用相同角频率。第 4 层参数也参与训练，尽管其位置编码规则不变，学到的统计量仍会变化。')
    add('## 在 512 token 的窗口里实际能走多远')
    add('重训后，i = 9 占所有 SWA 头旋转项合成振幅总和的 **'+format(float(layers["drop78","SWA"]["C9_fraction"]),".2%")+'**。该比例只在旋转项之间计算。i = 9 的角频率约为 0.001540 弧度/token，512 token 只走 0.788 弧度，约为一个周期的 12.55%。因此还要看窗口内的分数变化幅度。')
    add(r'固定每个头基于全部可见对的 $\bar A_i,\bar B_i$，在整数距离 $x=0,\ldots,512$ 扫描 $f_i(x)=(\bar A_i\cos(\theta_i x)+\bar B_i\sin(\theta_i x))/\sqrt{128}$。下表的极差为 $\max_x f_i(x)-\min_x f_i(x)$，先逐头算，再取 60 个头的中位数。')
    add('| 模型 | 观察频率 | 振幅中位数（未缩放） | 窗口极差中位数（logit） | 此项极差最大的头数 | 此项严格递减的头数 |')
    add('|---|---:|---:|---:|---:|---:|')
    windows=within_window()
    for m in ('baseline','partial47172','drop78'):
        a=[r for r in windows if r['model']==m]
        i=a[0]['focus_i']
        add(f"| {names[m]} | {i} | {np.median([r['C'] for r in a]):.2f} | {np.median([r['span'] for r in a]):.3f} | {sum(r['max_span_i']==i for r in a)} / 60 | {sum(r['decreasing'] for r in a)} / 60 |")
    add('\n重训模型的 i = 9 振幅中位数明显更大，窗口内的分数极差中位数却略小于两个对照的 i = 7。重训后 53 个头的 i = 9 项随距离严格递减，说明单个低频项也能在局部窗口内形成近强远弱的偏好。这只描述固定平均系数后的单频曲线，不能推出整头的注意力权重随距离单调变化，也不能代替按真实距离分组的均值。[逐头扫描结果](window.csv)')
    add('[每个 i 的原始表](frequencies.csv) · [每个 NoPE 坐标](dims.csv) · [逐头合计](heads.csv) · [逐层合计](layers.csv) · [按层及频率](layer_frequencies.csv) · [按层及坐标](layer_dims.csv) · [新模型原始分行统计](amplitudes/drop78.npz)')
    add('## 公式与采样')
    add('保留原始位置表，$\\theta_i=100000^{-i/16}$，平面坐标为 $(i,i+16)$。局部层第 1、2、3、5、6 层保留 $S=\\{0,1,2,3,4,5,6,9,10,11,12,13,14,15\\}$，$U=\\{7,8,23,24\\}\\cup\\{32,\\ldots,127\\}$。每头 28 维旋转、100 维不旋转。第 4 层保持 32 维旋转、96 维不旋转。所有层均无额外偏置，QK RMSNorm 后仍按 128 维统一缩放。')
    add(r'$$'+'\n'+r'\ell_{mn}=\frac{\sum_{j\in U}q_{mj}k_{nj}+\sum_{i\in S}(A_i\cos(\theta_i x)+B_i\sin(\theta_i x))}{\sqrt{128}},\qquad x=m-n.'+'\n'+'$$')
    add('在每个平面，$A_i=q_1k_1+q_2k_2$，$B_i=q_1k_2-q_2k_1$。图中对所有可见位置对先平均 A、B，然后计算')
    add('$$\n'+r'C_i=\sqrt{\bar A_i^2+\bar B_i^2},\qquad a_i=\frac{\operatorname{atan2}_{(0,2\pi]}(\bar B_i,\bar A_i)}{\theta_i},\qquad \rho_i=\frac{C_i}{\mathbb E\sqrt{A_i^2+B_i^2}}.'+'\n$$')
    add('取最小严格正峰位，零振幅时峰位无定义。未旋转维度保留每一维的带符号均值。表中绝对值之和按各维先取绝对值再相加，不等同于整个 NoPE 内积的绝对值。')
    add('采用同一批 ClimbMix 16 行、数学 8 行、代码 8 行，共 524,288 个查询位置。只取同文档因果可见位置对，包含自身，局部距离为 0–512。每个局部查询头共 195,817,384 对，全局头共 658,159,463 对。测量前向 FP32，系数累加 FP64。单对的距离曲线另见 [两对 token 的逐头图](../pair_distance/index.html)。')
    f,=(R/'runs/drop78').glob('*/recipe.json')
    with __import__('numpy').load(R/'amplitudes/drop78.npz',allow_pickle=False) as z:meta=json.loads(str(z['metadata']))
    add('## 复现与文件')
    add('训练使用 seed 42，数据种子 42，4 张 H100，全局批量 32，单条 16,384 token，预热 382 步，训练输入共 2,000,158,720 token。训练权重保留在集群，路径为 `'+meta['checkpoint']+'`。其 SHA-256 为 `'+val['drop78']['checkpoint_sha256']+'`。')
    add('[配置]('+str(f.relative_to(R))+') · [逐步日志]('+str(f.with_name('train.jsonl').relative_to(R))+') · [训练及复评脚本](launch.sbatch) · [测量脚本](probe.sbatch) · [训练代码](train/)')
    add('统计程序依赖相邻的 swa16 与 sparse_swa 目录保存的对照文件。训练时使用课程集群的 llmenv 与已有数据、对照权重，测量复用前次 swa16 的 CPU 归约内核。在新目录提交 launch.sbatch，完成后再运行 probe.sbatch。桌面端从本目录依次运行下列命令可复算本地报告。')
    add('```bash\npython3 -B val.py\npython3 -B summarize.py\npython3 -B render.py\npython3 -B viewer.py\npython3 -B plot.py\npython3 -B plot_all.py\npython3 -B report.py\n```')
    (R/'README.md').write_text('\n'.join('' if not x else x+('\n' if not x.startswith('|') else '') for x in s).replace('|\n差值','|\n\n差值').replace('|\n所有','|\n\n所有').replace('|\n![','|\n\n!['))
if __name__=='__main__':main()
