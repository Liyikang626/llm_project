"""Generate an offline table and a per-head slope history panel."""
from pathlib import Path
import csv,json,math
from html import escape
here=Path(__file__).resolve().parent
def read(p):
    with p.open() as f: return list(csv.DictReader(f))
data=read(here/'all_layers.csv')
by={(int(r['layer']),int(r['head'])):r for r in data}
ls={r['layer']:r for r in read(here/'layer_stats.csv')}
seq=read(here.parent/'report'/'s42'/'parameters.csv')
layers=[1,2,3,5,6]
def tint(z):
    end=(140,213,195) if z>1 else (246,180,122)
    a=min(1,abs(math.log2(z))/3)*.71+.04
    return 'rgb('+','.join(str(round(255+(c-255)*a)) for c in end)+')'
def cnum(s):return f'{float(s):.6f}'
html="""<!doctype html>
<html lang="zh"><meta charset="utf-8"><title>E 组 · ALiBi 斜率与 RoPE 主频</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{box-sizing:border-box}body{background:#eff4f5;margin:0;color:#142e40;font:18px "Helvetica Neue","PingFang SC","Hiragino Sans GB",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1500px;min-width:1180px;border-top:7px solid #007965;margin:auto;background:#fff;padding:32px 44px 36px}.small{display:flex;justify-content:space-between;color:#486278;font-size:18px;line-height:26px}
b{font-weight:650}.small b{color:#007462;letter-spacing:.7px}h1{font-size:36px;line-height:50px;margin:12px 0 4px;font-weight:680;letter-spacing:1px}
.desc{font-size:19px;color:#4c6370;margin:0 0 18px;line-height:31px}.caption{display:flex;justify-content:space-between;align-items:center;background:#f1f5f8;padding:12px 18px;border-radius:5px;color:#385363;font-size:17px}
i{display:inline-block;width:15px;height:15px;border-radius:3px;position:relative;top:2px}.up{background:#aedfd3}.dn{background:#f8cdab}.matrix{margin:12px -5px;width:calc(100% + 10px);table-layout:fixed;border-spacing:5px}
.matrix th{height:55px;text-align:center;color:#19394e;font-size:20px;padding:0;font-weight:630}
.matrix small{display:block;font-weight:400;font-size:15px;color:#537284;margin-top:3px}.matrix thead th{border-bottom:2px solid #d9e5e9;padding-bottom:8px}
td.id,td.orig{background:#f2f6f8;text-align:center;font-size:19px;color:#203b50;border-radius:5px}
.id{font-weight:bold}.cell{border-radius:5px;cursor:pointer;height:64px;text-align:center;padding:5px 6px}.cell:hover,.cell:focus{outline:2px solid #1d6573;outline-offset:-2px}
.cell .num{font-weight:640;font-size:20px;line-height:26px}.num span{font-size:17px;display:inline-block;margin-left:10px;font-weight:570;min-width:61px;text-align:right}.sub{font-size:15.5px;color:#4e6370;line-height:21px;letter-spacing:.6px}
tfoot td{text-align:center;color:#2a485a;font-size:17px;padding:10px 0 8px;font-weight:580;background:#eff4f7;border-radius:4px}
.foot{font-size:17px;line-height:29px;color:#496579;margin:8px 0 0}.foot strong{color:#1c394c}
#details{border-top:1px solid #cbdce0;margin-top:20px;padding-top:21px}h2{font-size:24px;margin:0}.inspector{display:grid;grid-template-columns: 1fr 1.15fr;gap:28px;margin-top:20px}.inspector table{border-collapse:collapse;font-size:16px;width:100%}.inspector td,.inspector th{padding:10px 6px;text-align:right;border-bottom:1px solid #dae4e9}.inspector td:first-child,.inspector th:first-child{text-align:left}svg{display:block;width:100%} #rng{width:95%}#xy{font-size:16px;text-align:center}#focus{color:#007462}
@media print{.cell{break-inside:avoid} #details{display:none}main{min-width:0;width:100%;padding:1px}}
</style>
<main><div id="plate"><div class="small"><b>0.1B　/　SWA 512　/　E 组</b><span>种子 42　 ·　 第 3,815 步　 ·　 60 个局部注意力头</span></div>
<h1>各层 ALiBi 斜率与 RoPE 主频</h1>
<p class="desc">15 个头的斜率增大，45 个减小。第 1 层的变化倍数中位数为 3.11×，第 5、6 层的 24 个头均低于初始化。</p>
<div class="caption"><div>上行　<b>最终斜率 s</b>　及 s / 初始值　　 <i class="up"></i> 增大　<i class="dn"></i> 减小</div>
<div>下行　主频编号 i　按 <b>原始基线 / 本轮 A / 本轮 E</b> 排列</div></div>
<table class="matrix"><colgroup><col style="width:7%"><col style="width:11%"><col span="5" style="width:16.4%"></colgroup>
<thead><tr><th>Head<small>从 0 编号</small></th><th>初始斜率<small>各局部层相同</small></th>"""
for l in layers:
    r=ls[str(l)]
    html+=f'<th>第 {l} 层<small>{r["increased"]} 个增大　{r["decreased"]} 个减小</small></th>'
html+='</tr></thead><tbody>'
db={}
for h in range(12):
    html+=f'<tr><td class="id">Q{h:02}</td><td class="orig">{cnum(by[1,h]["initial"])}</td>'
    for l in layers:
        row=by[l,h]
        k=f'L{l:02} Q{h:02}'
        ts=[(0,float(row['initial']))]+[(int(t['step']),float(t['slope'])) for t in seq if t['mode']=='E' and int(t['layer'])==l and int(t['head'])==h]
        assert ts[-1][1]==float(row['final'])
        db[k]=[row,ts]
        v=float(row['ratio'])
        col='#00644f' if v>1 else '#984516'
        info='  /  '.join(row[j+'_peak_i'] for j in ('original','A','E'))
        html+=f"""<td class="cell" style="background:{tint(v)}" tabindex="0" data-id="{k}"><div class="num">{cnum(row['final'])}<span style="color:{col}">{v:.3f}×</span></div><div class="sub">i　{info}</div></td>"""
    html+='</tr>'
html+='<tfoot><tr><td colspan="2">最终 / 初始 · 中位数</td>'+''.join(f'<td>{float(ls[str(l)]["median_ratio"]):.3f}×</td>' for l in layers)+'</tr></tfoot></table>'
html+='''<p class="foot"><strong>第 4 层</strong> 是全局注意力，Q00–Q11 均未设置 ALiBi。各格下行只比较相同层号与头号，不假定独立训练后仍有相同功能。<br>主频取可见位置对平均系数合成的 Cᵢ 最大项。原始基线和 A 使用 i = 0–15，E 使用 i = 0–7。斜率单位为 logit / token。</p></div>
<div id="details"><div class="small"><h2><span id="focus"></span>　斜率训练轨迹与频率对照</h2><span>点选上表任一单元格可切换</span></div>
<div class="inspector"><div><svg id="plot" viewBox="0 0 620 214"></svg><input type="range" id="rng" min="0" max="23" value="23"><div id="xy"></div></div><div><table id="summary"></table>
<p id="more" class="foot"></p></div></div>
<div class="foot">虚线为初始值，横轴为真实训练步数，滑动条按已保存的步骤取点。等效斜率为将该模型的主频分数除以 √128 后，在 0 到 512 的整数距离上用直线 α − s d 等权拟合得到的 s，仅描述该分量。表中额外保留了历史训练 47172 的数据。</div></div></main>'''
html+='<script>const db='+json.dumps(db,separators=(',',':'))+';'
html+='''
const $=id=>document.getElementById(id);
let cur='L01 Q08';
function draw(){
 let [row,t]=db[cur],a=t[0][1],ys=t.map(p=>p[1]),l=Math.min(...ys),h=Math.max(...ys);
 $('rng').max=t.length-1;
 let j=+$('rng').value, x=k=>108+480*t[k][0]/3815, y=v=>168-144*(v-l)/(h-l);
 $('focus').textContent=cur;
 let s='';
 for(let n=0;n<=4;n++){let u=l+n*(h-l)/4;s+='<path stroke="#dbe5ea" d="M108 '+y(u)+' h480"/><text fill="#486278" x="99" text-anchor="end" font-size="15" y="'+(y(u)+5)+'">'+u.toFixed(6)+'</text>'}
 s+='<path stroke="#617486" stroke-dasharray="5 4" d="M108 '+y(a)+' h480"/><polyline fill="none" stroke="#007965" stroke-width="3" points="'+t.map((p,k)=>x(k)+','+y(p[1])).join(' ')+'"/>';
 for(let n of [0,1000,2000,3000,3815])s+='<text text-anchor="middle" fill="#486278" font-size="16" x="'+(108+480*n/3815)+'" y="199">'+n+'</text>';
 s+='<circle r="5" fill="#be4f17" cx="'+x(j)+'" cy="'+y(t[j][1])+'"/>';
 $('plot').innerHTML=s;
 $('xy').textContent='第 '+t[j][0]+' 步　斜率 '+t[j][1].toFixed(7)+'　'+(t[j][1]/a).toFixed(3)+'×';
 $('summary').innerHTML='<tr><th>对照</th><th>主频 i</th><th>主频振幅</th><th>等效斜率</th><th>C₇</th></tr>'+Object.entries({original:'原始基线',A:'本轮 A',E:'本轮 E',ref47172:'历史 47172'}).map(([k,name])=>'<tr><td>'+name+'</td><td>'+row[k+'_peak_i']+'</td><td>'+(+row[k+'_peak_C']).toFixed(3)+'</td><td>'+(+row[k+'_peak_sfit']).toFixed(6)+'</td><td>'+(+row[k+'_C7']).toFixed(3)+'</td></tr>').join('');
 $('more').textContent='仅看 E 的 ALiBi，距离 512 处的偏置为 '+(+row.bias_at_512).toFixed(4)+'。未归一化权重乘数降为 ½ 的距离为 '+(+row.half_distance).toFixed(3)+' token。';
}
$('rng').oninput=draw;
for(let c of document.querySelectorAll('.cell')){
c.onclick=()=>{cur=c.dataset.id;$('rng').value=$('rng').max;draw();$('details').scrollIntoView({block:'nearest',behavior:'smooth'})};
c.onkeydown=e=>{if(e.key=='Enter')c.click()};}
draw();if(location.search.includes('print'))$('details').style.display='none';
</script></html>'''
(here/'index.html').write_text(html)
