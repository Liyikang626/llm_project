"""Build the three-page supplement from local summary tables and figures."""
from design import *
from analyze import F,read,curve,tag
def num(x,n=2):return f'{float(x):.{n}f}'
def pct(x,n=2):return f'{100*float(x):.{n}f}%'
def signed(x,n=5):return f'{float(x):+.{n}f}'.replace('-','−')
def by(path,key='mode'):
    return {r[key]:r for r in read(path)}
AT={r['label']:r for r in read('data/attention.csv') if r['source']=='all'}
OR={(r['label'],r['mode']):r for r in read('phase_test.csv')}
def first():
    rows=[]
    for i in range(18,24):
        t=tag(2,i);a=AT[t];s=F[t,0]
        rows.append(['Q'+str(i),a['peak_i'],num(s['C']),num(F[t,7]['C']),num(s['a'],3),num(s['rho'],4),pct(a['prev']),pct(a['prev_is_top'])])
    return page(1,'01　/　现象与干预','把相位拨动 1 弧度，读取位置就移动一格',f"""
<p class="lead">这个模型的 360 个局部头中，有 4 个头的合成振幅 C<sub>0</sub> 最大。它们恰好是第 2 层 Q20–Q23，都强烈偏好前一个 token。把全局层也算上，还有第 4 层 Q13，前一位的平均权重为 51.74%。</p>
<img src="phase.png" style="display:block;max-width:100%;max-height:355px;margin:8px auto"/>
<div class="call"><b>直接检验相位的作用。</b> 在第 0 个二维平面给 K 额外旋转 ±1 弧度，保持振幅、其他 126 维以及可见位置不变。逐查询重算 softmax 后，四个头在每段文本上的平均峰位都跟着走。这个实验说明相位可以控制读取的相对位置。</div>
<h2>第 2 层的六个头共享 KV3，偏好相同，强度不同</h2>
{table(['查询头','主频 i','C₀','C₇','a₀','ρ₀','前一位权重','前一位排第一'],rows,[3])}
<p>Q20 的 C₀ 仅比 C₇ 高 1.4%。同组 Q18 与 Q19 则由 i = 7 略胜或明显胜出，但前一位也是平均注意力最高的位置。第 6 层 Q19 的主频也为 7，它在 96.9% 的查询中把前一位排在首位。<b>按主频分组，会漏掉功能相近的头。</b></p>
<small>层从 1 开始计，Q、KV 与频率从 0 开始计。模型有 20 层，每逢第 4 层使用全局注意力。每头 128 维，前 32 维旋转。上表 C 为未缩放合成振幅，ρ 衡量相位一致性。振幅来自 32 行验证数据、每局部头 195,817,384 对。表中注意力来自 16,393 个完整窗口查询，图中干预使用更小的配对子集，两组原始均值略有差异。</small>
""")
def second():
    t='L02Q21'
    m={int(r['compare_d']):r for r in read('margins.csv') if r['label']==t}
    rows=[]
    for d in [0,2,7,428,512]:
        r=m[d];rows.append([d,*[signed(r[k],3) for k in ['actual','i0','i1','i7','rest','nope']],pct(r['fraction_win_no0'],1)])
    f=curve(t)
    return page(2,'02　/　点积与频率','最高频分辨相邻位置，慢频压低远处的重复峰',f"""
<p>设查询位置为 m，键位置为 n，距离 d = m − n。对归一化后、旋转前的向量，取二维坐标 (i, i+16)。记 q、k 在此平面上的方向为 α、β，长度为 r、s。每头的精确打分是</p>
<div class="formula">ℓ<sub>mn</sub> = [ N<sub>mn</sub> + ∑<sub>i=0</sub><sup>15</sup> r<sub>mi</sub>s<sub>ni</sub> cos(θ<sub>i</sub>d − (β<sub>ni</sub> − α<sub>mi</sub>)) ] / √128</div>
<p>N 是 96 维 NoPE 的点积。θ<sub>i</sub> = 100000<sup>−i/16</sup>，所以 θ<sub>0</sub> = 1，是转得最快的一项。令 A = q₀k₀ + q₁₆k₁₆，B = q₀k₁₆ − q₁₆k₀。将 Q21 的 A、B 分别按可见位置对平均，得到第 0 项的固定距离曲线</p>
<div class="formula">f₀(d) = (29.294 cos d + 68.779 sin d) / √128 ≈ 6.608 cos(d − 1.168)</div>
<p>Q21 在该平面的平均 Q 为 (1.156, 8.187)，平均 K 为 (−7.708, 4.668)。方向角约为 1.431 和 2.597 弧度，差值约 1.167。前一位的相对旋转正好抵消约 1 弧度，使 Q 和 K 几乎同向。</p>
<h2>只看第 0 项，约每 6.28 个 token 重复一次</h2>
{chart([('第 0 项',f[:,0]),('16 项合计',f.sum(1)),('合计去掉第 7 项',f.sum(1)-f[:,7])],16,[0,1,2,4,6,8,10,12,14,16],height=187,leg=185)}
<small>横轴为向前的整数距离，纵轴为除以 √128 后的固定系数分数，不含 NoPE。若单项恰好在 1 达峰，其相对相邻两点的优势是 C(1 − cos θ)/√128。等振幅下，i = 0 约为 i = 7 的 2.18 万倍。</small>
<h2>换回每个位置的真实 Q、K，哪一项拉开了分差？</h2>
{table(['对照 d','总分差','i = 0','i = 1','i = 7','其余 13 项','NoPE','删 i = 0 胜率'],rows,[0,3])}
<small>同一批 262,289 个完整窗口查询。分差 = 前一位分数 − 对照位置分数，先逐查询求差再平均。末列统计去掉第 0 项后前一位仍高于对照的查询比例。428 取自去掉第 7 项后的曲线峰位，属于事后诊断。</small>
<div class="call">与自己竞争时，i = 0 单项提供 <b>+3.913</b>，其余项抵消 1.06。对距离 7，i = 1 提供 +2.266。对 428，i = 7 提供 <b>+6.580</b>。在真实打分中删除第 7 项后，约 90% 的注意力落到距离 65–512。</div>
""")
def third():
    rows=[]
    l=by('phase_loss.csv')
    ls=by('data/loss_summary.csv')
    for mode,label in [('centroid_i0','第 0 项换用其他文本的均值向量'),('average_probs','四头共用平均注意力分布'),('force_prev','强制只读前一位'),('force_self','强制只读自己'),('phase_minus1','第 0 项相位 −1 弧度'),('phase_plus1','第 0 项相位 +1 弧度'),('no_rotation_L02Q20-23_i0','第 0 项只停转，保留点积'),('zero_L02Q20-23','四头输出一起清零')]:
        r=l.get(mode) or ls[mode]
        rows.append([label,signed(r['delta']),signed(r.get('lo') or r.get('low95')),signed(r.get('hi') or r.get('high95')),str(r.get('positive') or r.get('positive_rows') or 0)+'/12'])
    return page(3,'03　/　上下游证据','为什么会在第 2 层成组出现？',f"""
<p class="lead">第 2 层已经能利用第一层写入的共同方向，同时还有足够多的后续层能使用前一位信息。共享的 K 把这个偏好传给多个查询头。以下分别检验输入来源、预测作用和后续层变化。</p>
<h2>一　第一层为 Q 和 K 提供了近乎固定的方向</h2>
<p>将进入第 2 层的残差拆成原始词嵌入、第一层注意力输出和 MLP 输出。固定原前向的 RMS 分母，按线性投影把每一部分沿平均向量的贡献拆开。三个分量相加可以还原均值。</p>
{table(['Q21 的第 0 平面','词嵌入','第一层注意力','第一层 MLP','合计'],[['平均 Q 方向','0.76%','66.47%','32.77%','100%'],['共享平均 K 方向','0.35%','67.80%','31.85%','100%']])}
<p>重新计算归一化后，若直接把词嵌入交给第 2 层，Q21 前一位权重从 77.40% 降至 0.21%。保留第一层注意力、跳过 MLP 时为 70.26%。跳过第一层注意力、在词嵌入上重算 MLP 时为 81.15%。两条分支都能支持该偏好，表内比例衡量方向投影，不能当作功能贡献率。</p>
<h2>二　冻结模型，只改变 Q20–Q23，然后重算到最后一层</h2>
{table(['改动','Δ损失','95% 下界','95% 上界','损失增加'],rows,[0,2])}
<small>每个来源选 4 段，每段 2,048 个输入，排除跨文档预测后共 24,558 个目标。基准损失 1.216565。均值来自另 20 行。强制读前一位时段首读自身。区间为按来源分层的 10,000 次行配对重采样。它只反映样本波动。</small>
<p><b>直接让四头只读前一位，损失仅增 0.00041，区间含零。</b> 只读自己则增加 0.05675，12 段均变差。把第 0 项的 Q、K 固定成其他文本的均值后，Q21 前一位权重仍有 77.35%。这支持用前一位读取近似其主要作用，现有样本量尚不足以证明等价。</p>
<h2>三　后续层能用前一位信息做什么？</h2>
<p>例如出现过 A B，当前又看到 A。若历史 B 的表示含有它前一位 A 的信息，后续头就可能用 A 找到 B。我们统计了第 6 层 Q00 对历史中所有「前一位与当前同 ID」位置的注意力。</p>
<div class="call">原值 <b>38.01%</b>。屏蔽这四个头的前一位后为 <b>35.49%</b>，仅屏蔽距离 2后为 <b>38.58%</b>。两种干预相差 −3.08 个百分点，配对区间 [−3.60, −2.61]。结果支持跨层依赖，仍有其他信息通路。</div>
<small>同一组前缀中 12,873 个有完整历史的查询。以上为单个训练终点的机制证据。第 2 层是否必然承担该任务、传递的具体内容和经由哪些中间层，尚待跨种子和路径控制实验检验。</small>
""")
if __name__=='__main__':
    (P/'report.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>0.8B Partial RoPE · 第 2 层高频头</title><style>'+CSS+'</style><body>'+first()+second()+third()+'</body></html>')
