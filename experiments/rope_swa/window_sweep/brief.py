"""Build an editable, offline A4 research brief from measured checkpoints."""
from collections import Counter
from html import escape
from frequencies import measure,load_eval
from predictions import P,WINDOWS,THETA,SWA
from pathlib import Path
import numpy as np

header="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>滑动窗口如何影响 RoPE 的频率选择</title>
<style>
@page{size:A4;margin:0}
*{box-sizing:border-box} body{margin:0;background:#fff;color:#162e42;font:14px/1.51 "PingFang SC","Hiragino Sans GB",sans-serif;font-variant-numeric:tabular-nums;-webkit-print-color-adjust:exact;print-color-adjust:exact}
main{width:210mm;margin:auto;padding:10mm 14mm 7mm}header{display:flex;justify-content:space-between;letter-spacing:1px;font-weight:600;border-top:4px solid #00756c;color:#00685d;padding-top:8px;font-size:13px}
sub{line-height:0}h1{letter-spacing:-1px;font-size:32px;line-height:1.28;margin:12px 0 6px}
p{margin:5px 0}strong,b{font-weight:600}b,.green{color:#006960}strong{color:#122b3a}
h2{font-size:18px;margin:12px 0 5px;line-height:1.4}h2 i{font:600 16px "Helvetica Neue";color:#00776d;padding-right:9px}
.lead{font-size:15px;color:#233f53;line-height:1.6;margin:7px 0 12px}
.summary{border-left:3px solid #00847a;padding:7px 13px;background:#ecf6f4}
small,footer{display:block;color:#456174;line-height:1.55;font-size:12px}
table{border-collapse:collapse;width:100%;margin:9px 0 6px;line-height:1.35;font-size:13px}
th,td{padding:4px 7px;border-bottom:1px solid #dbe5e8;text-align:center;white-space:nowrap}th{background:#203b50;color:#fff;font-weight:500}
td:first-child,th:first-child{text-align:left}td:first-child{color:#304e5e}
.matrix{table-layout:fixed}.matrix td{font-family:"Helvetica Neue",sans-serif}.matrix td:first-child{font-family:"PingFang SC";font-weight:500}
.matrix th:first-child,.matrix td:first-child{width:100px}
.matrix td:not(:first-child){border-left:2px solid white}.matrix td{padding:3px 4px}
.note{font-size:13px}.loss td,.loss th{padding:4px 9px}
.loss th:nth-child(2),.loss td:nth-child(2){text-align:right;width:86px}.loss th:last-child,.loss td:last-child{text-align:left;padding-left:20px}
.loss tr:nth-child(even){background:#f5f8fa}.loss tr:last-child{background:#e4f4ef;font-weight:600}
footer{border-top:1px solid #9ab4bb;padding-top:8px;margin-top:14px;font-size:11.5px}a{color:#15665f;text-decoration:underline;text-underline-offset:2px}
</style>
<main>
<header><span>大语言模型训练研究　 /　阶段汇报</span><span>Partial RoPE　 ·　 0.1B 与 0.8B</span></header>
<h1>滑动窗口如何影响 RoPE 的频率选择？</h1>
<p class="lead">我们考察两个问题。改变滑动窗口（SWA）的大小，注意力头偏好的频率会怎样变化？如果把这些频率对应的坐标改成不旋转，模型还能否学会相似的距离偏好？</p>
<div class="summary"><b>主要发现</b>　{{takeaway}}</div>
<h2><i>01</i>两种规模的模型都在局部层偏好同一频率</h2>
<p>我们对每个注意力头逐频测量 QK 点积的振幅 C<sub>i</sub>、峰值距离 a<sub>i</sub> 和相位一致性 ρ<sub>i</sub>，将跨样本合成振幅最大的频率定义为该头的主频。编号越大，频率越低。窗口为 512 时，0.1B 和 0.8B 原始模型分别有 <b>55/60</b> 和 <b>331/360</b> 个局部头选中 i = 7，全局头分别为 0/12 和 0/120。该频率的周期约为 968 个 token。</p>
<h2><i>02</i>只改变局部窗口，观察主频如何移动</h2>
<p>0.1B 的五个局部层使用相同的窗口 W，第 4 层始终全局可见。各组保持频率表、数据顺序、初始种子和训练预算一致。下表每列统计 60 个局部头，颜色越深表示选中该频率的头数越多。</p>
{{matrix}}
<small>损失为完整验证集的交叉熵，单位为 nats/token，越低越好。512 复用另一份与新实验同配置的四卡对照。</small>
<p>{{result}}</p>
<h2><i>03</i>移除主频后，已有权重与从头训练的表现差别很大</h2>
<table class="loss"><tr><th>0.1B 局部层的改动（W = 512）</th><th>验证损失</th><th>观察结果</th></tr>
<tr><td>保留全部 16 对旋转坐标</td><td>1.98375</td><td>四卡对照，49/60 个头选中 i = 7</td></tr>
<tr><td>冻结权重，关闭 i = 7、8 的旋转</td><td>3.58492</td><td>同一份对照权重的性能大幅下降</td></tr>
<tr><td>同样四维改为 NoPE，从头训练</td><td>1.98688</td><td>57/60 个头转向更低频的 i = 9</td></tr>
<tr><td>只旋转前 8 对，其余维度不旋转</td><td>1.98309</td><td>与四卡对照接近</td></tr>
<tr><td>在前一组基础上加固定 ALiBi</td><td>1.97771</td><td>比只旋转前 8 对再降低 0.00538</td></tr></table>
<p>重训后，53/60 个头的 i = 9 平均分数曲线在窗口内严格递减，说明更低频也能形成近强远弱的距离偏好。只留 i = 7 的八组缩放实验中，最好的损失为 2.00966，表明仅保留主频仍会损失性能。</p>
<footer>
<b>实验范围</b>　0.1B 每组约 20 亿 token，3,815 步。逐头统计取自然语言、数学和代码共 32 行，损失用完整 256 行复评。另做了 Full RoPE、NoPE、四频与整块缩放对照，并跟踪了四个种子的早期训练。窗口和消融实验各配置仅一个训练种子，性能差异有待复验。<br>
<b>相关工作</b>　<a href="https://arxiv.org/abs/2410.21216">HoPE 的激活频带</a>　·　<a href="https://arxiv.org/abs/2607.07678">位置尺度匹配</a>　·　<a href="https://arxiv.org/abs/2609.02986">正余弦协方差模型</a>　　本文用局部窗口近似距离尺度，按合成振幅检验主频。
</footer></main></html>"""

def make():
    peaks={};losses={}
    for w in WINDOWS:
        if not (P/f'amplitudes/w{w}.npz').exists(): continue
        records=measure(w)[0]
        v=np.array([r['C'] for r in records]).reshape(2,6,12,16)
        peaks[w]=Counter(v[0,np.array(SWA)-1].argmax(-1).ravel())
        losses[w]=load_eval(f'w{w}')[2]['val_loss']
    def line(label,values,tag='td'):
        return '<tr>'+''.join(f'<{tag}>{x}</{tag}>' for x in [label]+list(values))+'</tr>'
    chart='<table class="matrix">'+line('窗口 W',WINDOWS,'th')
    for i in [5,6,7,8,9,'其他']:
        cells=''
        for w in WINDOWS:
            if w not in peaks:
                cells+='<td>—</td>'
                continue
            n=peaks[w][i] if type(i)==int else 60-sum(peaks[w][k] for k in range(5,10))
            bg=f'rgba(0,110,100,{.035+.965*n/60:.4f})'
            fg='#fff' if n>=29 else '#143842' if n else '#8ba4b0'
            cells+=f'<td style="background:{bg};color:{fg};font-weight:{650 if n>=29 else 400}">{n}</td>'
        chart+='<tr><td>'+('主频 i = '+str(i) if i!='其他' else '其余频率')+'</td>'+cells+'</tr>'
    chart+=line('验证损失',[f'{losses[w]:.5f}' if w in peaks else '—' for w in WINDOWS])+'</table>'
    assert len(peaks)==8
    takeaway,result=(P/'brief_results.txt').read_text().strip().splitlines()
    doc=header.replace('{{matrix}}',chart).replace('{{takeaway}}',takeaway).replace('{{result}}',result)
    (P/'brief.html').write_text(doc)
if __name__=='__main__':make()
