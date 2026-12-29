"""Generate an offline detail view. No web server or network dependencies."""
import csv,json
from pathlib import Path
root=Path(__file__).resolve().parent
def read(fn):
    with (root/f'{fn}.csv').open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
data={}
for h in read('heads'):
    key=f"{h['layer']}-{h['head']}"
    data.setdefault(key,{})[h['model']]=dict(peak=int(h['peak_i']),slope=float(h['slope']) if h['slope'] else None,f=[])
for r in read('frequencies'):
    d=data[f"{r['layer']}-{r['head']}"][r['model']]['f']
    assert len(d)==int(r['i'])
    d.append([float(r[k]) for k in ['theta','C','a','rho']])
assert len(data)==72 and sum(len(g['f']) for d in data.values() for g in d.values())==2496
html="""<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RoPE 逐头测量 · E / D / C</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#122740;background:#f3f6f9;font:15px/1.5 system-ui,'PingFang SC',sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1390px;margin:auto;padding:26px 32px}header,.line{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
small,.meta{font-size:13px;color:#52657b} .tag{color:#006a65;letter-spacing:1.5px;font-weight:650;font-size:12px}h1{font-size:28px;letter-spacing:-.5px;margin:3px 0}a{color:#005a89;text-decoration:none}a:hover{text-decoration:underline}
nav{display:flex;gap:19px;font-size:14px}.controls{background:white;padding:13px 18px;border:1px solid #dae2ea;border-radius:12px;margin:18px 0 15px}
.tools{display:flex;align-items:center;gap:7px;flex-wrap:wrap}button{font:inherit;font-size:14px;cursor:pointer;border:1px solid #dbe4ec;border-radius:6px;padding:5px 12px;color:#344d67;background:#fff}
button:hover{background:#edf5fb}button[aria-pressed=true]{background:#173651;color:white;border-color:#173651}#heads{display:grid;grid-template-columns:repeat(12,1fr);margin-top:13px;gap:7px}
#heads button{padding:6px 0 5px;font-weight:600} #heads span{display:flex;font-size:12px;justify-content:center;gap:8px;font-weight:600;padding-top:3px}#heads b{font-weight:600;color:var(--ink)}#heads button[aria-pressed=true] b{color:var(--light)}
#hdr{font-size:18px;font-weight:650}.legend{font-size:13px;color:#486178}.cols{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin:10px 0 14px;align-items:start}
section{background:#fff;border-radius:10px;overflow:hidden;border:1px solid #dbe4ec;border-top:4px solid var(--ink)}section>div{padding:10px 14px 9px}.name{color:var(--ink);font-size:17px;font-weight:700}section a{font-size:13px}
table{border-collapse:collapse;width:100%;font-size:clamp(12px,1.02vw,14px);line-height:1.65}th,td{padding:3px 9px;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:center;padding-right:1px;color:#50637b}
th{background:#edf2f7;font-weight:600}tr+tr td{border-top:1px solid #f1f3f6}td:nth-child(3){background:linear-gradient(to right,var(--light) var(--w),transparent var(--w))}tr.peak td{color:var(--ink);font-weight:750;background-color:var(--pale)}
tr.over td{background-color:#fff2cf}section footer{font-size:13px;color:#54687c;line-height:1.7;padding:11px 14px;background:#fafbfd}details{font-size:14px;color:#475d71;line-height:1.8}summary{cursor:pointer;color:#164c63}
@media(max-width:1120px){main{padding:15px} .cols{gap:7px}th,td{padding:4px}#heads{grid-template-columns:repeat(6,1fr)}}
@media(max-width:890px){.cols{grid-template-columns:1fr}table{font-size:14px}th,td{padding:4px 8px}.controls{padding:10px}button{padding:4px 8px}#heads span{gap:4px}}
@media(max-width:500px){#heads{grid-template-columns:repeat(4,1fr)}main{padding:10px}h1{font-size:24px}nav{gap:10px}table{font-size:12px}}
</style>
<main>
<header><div><div class="tag">0.1B　/　SEED 42　/　STEP 3,815</div><h1>RoPE 逐头测量</h1></div>
<nav><a id="layerFig">本层对照图 ↗</a><a href="frequencies.csv">频率数据 CSV</a><a href="heads.csv">逐头汇总 CSV</a></nav></header>
<div class="controls">
<div class="line"><div id="layers" class="tools"></div><small id="measure"></small></div>
<div id="heads"></div>
</div>
<div class="line"><div id="hdr"></div><div class="legend">Q 编号下依次为 E、D、C 的主频编号　·　横条按当前三个头的最大 C 统一缩放</div></div>
<div class="cols" id="cols"></div>
<details open><summary>如何读表</summary>
粗体行是本组振幅最大的频率。悬停一行可同时查看三组的相同频率。θ 的单位是弧度 / token。a 为最小严格正峰位，单位为 token，可能超出窗口。ρ 接近 1 表示相位一致性高。<br>
统计基于同一批 32 行验证文本，每个可见位置对权重相同。C 由平均余弦和正弦系数合成，未除以 √128。ALiBi 参与模型前向，斜率 s 单独列出。不同模型中编号相同的头未必承担相同功能。
</details>
</main>
<script>
const data=DATA_HERE, keys=['E','D','C'], css=['--ink:#006e5b;--light:#99e2d2;--pale:#e3f6f0','--ink:#6741a5;--light:#d4bef6;--pale:#f2edfc','--ink:#085d9d;--light:#abd9fd;--pale:#e3f2ff'];
const $=id=>document.getElementById(id),Q=h=>'Q'+String(h).padStart(2,'0');
const url=new URLSearchParams(location.search);let l=Number(url.get('layer'))||2,h=Number(url.get('head'))||0;
if(!data[l+'-'+h]){l=2;h=0}
function draw(){
const global=l===4, G=data[l+'-'+h], maxC=Math.max(...keys.map(k=>G[k].f[G[k].peak][1]));
$('layers').innerHTML=Array.from({length:6},(_,j)=>'<button aria-pressed="'+(l===j+1)+'" onclick="l='+(j+1)+';draw()">第 '+(j+1)+' 层</button>').join('');
$('measure').textContent=global?'全局注意力　·　每头 658,159,463 个位置对':'SWA 512　·　每头 195,817,384 个位置对';
$('layerFig').href='figures/layer_'+l+'.png';
$('heads').innerHTML=Array.from({length:12},(_,j)=>'<button aria-pressed="'+(h===j)+'" onclick="h='+j+';draw()">'+Q(j)+'<span>'+keys.map((k,a)=>'<b style="'+css[a]+'">'+data[l+'-'+j][k].peak+'</b>').join('')+'</span></button>').join('');
$('hdr').textContent='第 '+l+' 层　/　'+Q(h)+'　/　KV '+Math.floor(h/3);
$('cols').innerHTML=keys.map((k,j)=>{
let {f,peak,slope}=G[k];
return '<section style="'+css[j]+'"><div><div class="line"><span class="name">'+k+' 组　'+(global?'无偏置':j===0?'可学习 ALiBi':'固定 ALiBi')+'</span><a href="figures/'+k+'/layer_'+l+'.png">整层图片 ↗</a></div><div class="line meta"><span>主频 i = '+peak+'　·　'+f.length+' 对</span><span>'+(global?'全局层':'s = '+slope.toFixed(6))+'</span></div></div><table><thead><tr><th>i</th><th>θᵢ</th><th>Cᵢ</th><th>aᵢ</th><th>ρᵢ</th></tr></thead><tbody>'+
f.map(([t,c,a,r],i)=>'<tr class="'+(i===peak?'peak':'')+'" data-i="'+i+'"><td>'+i+'</td><td title="'+t+'">'+t.toPrecision(6)+'</td><td title="'+c+'" style="--w:'+(100*c/maxC)+'%">'+c.toFixed(4)+'</td><td title="'+a+'">'+a.toPrecision(6)+'</td><td title="'+r+'">'+r.toFixed(5)+'</td></tr>').join('')+
'</tbody></table><footer>'+(f.length==8?'原 i = 8–15 的 16 维归入 NoPE，共 112 维不旋转。':'32 维旋转，另有 96 维不旋转。')+'</footer></section>';
}).join('');
document.querySelectorAll('tr[data-i]').forEach(el=>{
function mark(v){document.querySelectorAll('tr[data-i="'+el.dataset.i+'"]').forEach(x=>x.classList.toggle('over',v))}
el.onmouseenter=()=>mark(true);el.onmouseleave=()=>mark(false)});
}
draw()
</script></html>"""
(root/'index.html').write_text(html.replace('DATA_HERE',json.dumps(data,separators=(',',':'))),encoding='utf-8')
