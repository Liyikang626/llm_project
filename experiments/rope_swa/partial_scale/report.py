"""Build the experiment note from re-evaluation and log records."""
from results import P, read, ORDER, DS
import math

def main():
    results = {r['model']:r for r in read('results.csv')}
    records = {(r['model'],r['reference'],r['source']):r for r in read('paired.csv')}
    names={'partial47172':'√128 · 四卡对照 47172','baseline':'√128 · 原始 baseline',
           **{m:f'√{d}' for m,d in DS.items()}}
    hist=read('history.csv')
    matched='partial47172'
    best=min(DS,key=lambda k:float(results[k]['val_loss']))
    diff=records[best,matched,'all']
    old=records[best,'baseline','all']
    note=[]
    def add(x):note.append(x)
    def fmt(v):return f'{float(v):.6f}'
    def sign(v):return f'{float(v):+.6f}'
    def ci(r):return f"[{sign(r['low95'])}, {sign(r['high95'])}]"
    def mdtable(headers,rows):
        b=['| '+' | '.join(headers)+' |','|---|'+'---:|'*(len(headers)-1)]
        b+=['| '+' | '.join(row)+' |' for row in rows]
        return '\n'.join(b)
    add('# 0.1B Partial RoPE 的旋转项缩放实验')
    add('[验证损失高清图](val_loss.png) · [23 组交互图](all_val_loss.html) · [20 个验证点](history.csv) · [最终复评](results.csv) · [逐行配对差值与区间](paired.csv)')
    add(f"三组新训练中，旋转项除以 **{names[best]}** 的最终复评损失最低，为 **{fmt(results[best]['val_loss'])}**。相对同为四卡训练的原始系数对照 47172，损失差为 **{sign(diff['delta'])}**，相对原始 baseline 为 **{sign(old['delta'])}**。负值表示损失下降。")
    add('![完整曲线、训练末段及相对同一步对照的差值](val_loss.png)')
    add('## 最终 checkpoint 复评')
    add('表中各项均用同一程序重载权重，按有效预测目标数加权计算交叉熵，单位为 nats/token。对照 47172 和三个新实验同为四卡，模型与数据种子均为 42。原始 baseline 单列，方便与之前的实验对照。')
    def row(m):
        r=results[m]
        delta,interval=('0.000000','—') if m==matched else (sign(r['delta']),ci(r))
        return [names[m],f"{float(r['relative_gain']):.3f}×",fmt(r['val_loss']),delta,interval,fmt(r['climbmix']),fmt(r['megamath']),fmt(r['swallowcode'])]
    add(mdtable(['旋转项除数','相对系数','复评损失','相对 47172','配对 95% 区间','ClimbMix','MegaMath','SwallowCode'],[row(m) for m in ORDER]))
    add('完整验证集的 256 行来自 ClimbMix 128 行、MegaMath-Web-Pro 64 行、SwallowCode-v2 64 行，共 4,189,795 个有效目标。配对区间使用固定种子 42，在三个数据源内分别有放回抽取验证行，五个模型共享抽样索引，按有效目标总数重新加权，重复 10,000 次。区间只反映固定权重在验证行上的抽样波动。每个新配置只训练了一个种子，也没有校正比较多个配置带来的选择效应。')
    add('## 验证曲线')
    add('每条曲线按真实步数连接 20 个验证点。交互图默认显示本次五条曲线，可以选择“与 47172 的差”、放大最后几次验证，或切换到全部 23 组。以下数字均取自训练日志，保留最后一步的原始读数。原始 baseline 的训练和本次逐行复评存在微小数值差异，两种口径分开显示。')
    add(mdtable(['训练步数']+[names[m] for m in ORDER],[[r['step']]+[fmt(r[m]) for m in ORDER] for r in hist]))
    add(mdtable(['新配置','低于 47172 的验证点','低于原始 baseline 的验证点','复评差值相对原始 baseline','配对 95% 区间'],[
        [names[m],results[m]['better_than_47172_steps']+' / 20',str(sum(float(r[m])<float(r['baseline']) for r in hist))+' / 20', sign(records[m,'baseline','all']['delta']), ci(records[m,'baseline','all'])] for m in DS]))
    add('## 改了什么')
    add('从原始 Partial RoPE 出发，六层都保留 16 对旋转坐标 $(i,i+16)$，其中 $i=0,\\ldots,15$，$\\theta_i=100000^{-i/16}$。第 1、2、3、5、6 层的 SWA 距离仍为 0 到 512，第 4 层仍为全局因果注意力，六层都调整旋转项系数。各头保留原有的 96 维 NoPE。没有删去任何频率，也没有添加 ALiBi。')
    add(r"""$$
\ell_{mn}(d)=
\frac{1}{\sqrt d}\sum_{i=0}^{15} (q_m^{(i)})^\top R^{(i)}_{n-m}k_n^{(i)}
+\frac{1}{\sqrt{128}}\sum_{j=32}^{127}q_{mj}k_{nj},
\qquad d\in\{128,64,32,16\}.
$$""")
    add(r'这里 $q,k$ 是 QK RMSNorm 后、旋转前的向量。实现上，Q 和 K 的旋转部分各乘 $(128/d)^{1/4}$，再统一使用注意力内核原有的 $1/\sqrt{128}$。两个增益相乘后，旋转项相对对照的倍数依次为 $1,\sqrt 2,2,2\sqrt 2$。NoPE 的系数固定，重训后它学到的内积仍可变化。')
    add('## 原始文件与复现')
    add('每个新模型从头训练 3815 步，每步 32 条、每条 16,384 token，共 2,000,158,720 个输入 token。每组使用 4 张 H100，每卡微批量 2，梯度累积 4 次，预热 382 步，峰值学习率 0.01，最小学习率 0.00003。')
    artifacts=[]
    for m in DS:
        f,=(P/'runs'/m).glob('*/recipe.json')
        path=f.parent.relative_to(P)
        artifacts.append([names[m],f.parent.name,f'[训练配置]({path}/recipe.json)',f'[逐步记录]({path}/train.jsonl)',f'[逐行复评](metrics/{m}.csv)'])
    add(mdtable(['旋转项除数','作业','配置','训练','验证'],artifacts))
    add('[所有 checkpoint 的集群路径及 SHA-256](checkpoints.csv) · [验证数据哈希与逐行复评](metrics/) · [23 组历史曲线](all_val_loss.csv) · [前 20 组原始记录](previous.csv) · [去掉 i = 7、8 的独立实验](../drop78/README.md)')
    add('最终权重保留在集群。训练使用课程集群的 llmenv 和既有训练集、验证集及对照权重。复跑时在空输出目录放入 [训练代码](train/)、[提交脚本](launch.sbatch)、[CPU 检查](check_tables.py)、[GPU 检查](verify_cuda.py) 和 [训练文件校验清单](training.sha256)，再用 sbatch 提交。每个任务先检查六层的频率、掩码、分数及梯度，再训练和复评。两个对照由 √64 任务额外复评。')
    add('在本地用 Python 3.11、NumPy 和 Pillow 运行下列命令可从记录重建报告。绘图脚本使用 macOS 的 Hiragino Sans GB 和 Menlo 字体。')
    add('```bash\npython3 -B results.py\npython3 -B plot.py\npython3 -B report.py\n```')
    (P/'README.md').write_text('\n\n'.join(note)+'\n')
if __name__=='__main__':main()
