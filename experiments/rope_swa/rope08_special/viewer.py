"""Rebuild the standalone 0.8B distance-curve explorer with Python's standard library."""

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "rope08"
PARTS = ("nope_share", "changed_drop_N", "relerr_N_fixedR")
PLANES = ("C", "a", "rho", "A", "B", "mean_C")


def read_rows(path):
    with (SOURCE / path).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def load_data():
    """Index heads by position, check geometry and cross-check the two source tables."""
    ro = {}
    for r in read_rows("data/rope.csv"):
        layer, h, kv, i = (int(r[k]) for k in ("layer", "head", "kv_head", "i"))
        key = layer, h, i
        if key in ro or kv != h // 6 or r["model"] != "partial08":
            raise ValueError(f"Invalid RoPE record at {key}")
        ro[key] = r
    local = {r["group"]: r for r in read_rows("qk_parts/by_head.csv")}
    if len(ro) != 20 * 24 * 16 or len(local) != 15 * 24:
        raise ValueError("Expected 7,680 frequency records and 360 SWA heads.")
    theta = [float(ro[1, 0, i]["theta"]) for i in range(16)]
    heads = []
    for layer in range(1, 21):
        global_layer = layer % 4 == 0
        for h in range(24):
            name = f"L{layer:02d}Q{h:02d}"
            n = int(ro[layer, h, 0]["n_pairs"])
            f = []
            for i, t in enumerate(theta):
                r = ro[layer, h, i]
                values = [float(r[k]) for k in PLANES]
                c, a, rho, A, B, mean_c = values
                if not (math.isclose(t, 100000 ** (-i / 16), rel_tol=1e-12)
                        and float(r["theta"]) == t and int(r["n_pairs"]) == n
                        and 0 < a <= math.tau / t and math.isclose(c, math.hypot(A, B))
                        and math.isclose(c, mean_c * rho)
                        and math.isclose(A, c * math.cos(t * a), abs_tol=1e-11)
                        and math.isclose(B, c * math.sin(t * a), abs_tol=1e-11)):
                    raise ValueError(f"Inconsistent coefficients at {name} / {i}")
                f.append(values)
            part = None
            if not global_layer:
                row = local[name]
                if int(row["pairs"]) != n or not math.isclose(float(row["C7_merged"]), f[7][0]):
                    raise ValueError(f"Mismatch in NoPE and RoPE samples at {name}")
                part = [float(row[k]) for k in PARTS]
            heads.append(dict(n=n, f=f, part=part))
    return {"theta": theta, "heads": heads}


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>0.8B · RoPE 分数随距离如何变化</title>
<style>
:root{--ink:#142d40;--sub:#51697a;--teal:#00685c;--line:#dae4ea;--wash:#e2f3ee;--mono:Menlo,Consolas,monospace}
*{box-sizing:border-box}body{margin:0;color:var(--ink);font:14px/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;background:#f3f7f9;font-variant-numeric:tabular-nums}
main{max-width:1600px;margin:auto;padding:0 clamp(10px,2.6vw,44px) 38px}header{border-top:4px solid var(--teal);padding:15px 0}
p,h1,h2,h3{margin:0}h1{font-size:clamp(22px,2.1vw,30px);letter-spacing:-.02em}h2{font-size:17px}h3{font-size:14px}
strong,.accent{color:var(--teal)}small,.muted,footer{font-size:13px;color:var(--sub)}.mono{font-family:var(--mono)}
.flex,.between,.buttons{display:flex;align-items:center;gap:7px 12px;flex-wrap:wrap}.between{justify-content:space-between}.buttons{gap:5px}
button,select,input{font:inherit;color:inherit}button,select,input[type=number]{padding:5px 9px;border-radius:6px;background:white;border:1px solid #c7d6df}
button,select,input[type=range]{cursor:pointer}button:hover,select:hover{border-color:var(--teal)}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #2e83be;outline-offset:1px}
button[aria-pressed=true]{color:white;background:var(--teal);border-color:var(--teal)}
.card{padding:15px 17px;background:#fff;border:1px solid var(--line);border-radius:12px;min-width:0;margin-bottom:13px}
.pair{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(485px,1fr);gap:13px;align-items:start}
#links button,.compact button{font-size:13px;padding:4px 8px}
#links{flex:1}.guide{color:var(--teal);font-weight:600}
#policy{border:0;accent-color:var(--teal);vertical-align:middle;margin:0 3px 0 0}.sep{height:1px;background:#e6edf1;margin:10px 0}
#legend{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin:11px 0 6px}
#legend button{background:#fff;color:var(--ink);border-color:var(--line);text-align:left;padding:7px 10px;min-width:0}
#legend button[aria-pressed=true]{border-top:3px solid var(--color);padding-top:5px;background:var(--shade)}
#legend b{display:block;color:var(--color);font:600 clamp(16px,1.45vw,21px) var(--mono);margin-top:3px}
#legend button[aria-pressed=false]{opacity:.62;background:#f4f6f8}#legend small{display:block;font-size:12px;margin-top:3px}
#plot{display:block;width:100%;height:303px;touch-action:pan-y;cursor:crosshair}
#canvasBox{position:relative}#cursor{display:block;position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
#scrub{display:flex;align-items:center;gap:9px;margin-top:3px}#scrub input[type=number]{width:83px;font:600 14px var(--mono)}
#scrub input[type=range]{width:0;min-width:65px;flex:1;accent-color:var(--teal)}
.hint{font-size:13px;line-height:1.65;color:var(--sub);margin-top:8px}
.wrap{overflow:auto;border-radius:7px;border:1px solid var(--line);margin:9px 0}
table{border-collapse:separate;border-spacing:0;width:100%;font:13px/1.35 var(--mono);white-space:nowrap;text-align:right}
td,th{padding:0 6px;height:28px;border-bottom:1px solid #eaf0f3}
th{background:#f0f5f8;color:var(--sub)}td:first-child,th:first-child{text-align:center;padding:0}
tr:last-child td{border-bottom:0}tbody tr{cursor:pointer}tbody tr:nth-child(even){background:#f9fbfc}
tbody tr:hover{background:#eef5fa}td button{border:none;display:block;width:100%;border-radius:0;padding:5px 6px}
td button:focus-visible{outline-offset:-3px}.selected td{box-shadow:inset 0 1px var(--teal),inset 0 -1px var(--teal)}
.big{font-weight:700}.bar{background:linear-gradient(90deg,var(--tint) var(--width),transparent var(--width))}
.negative{color:#a94318}.positive{color:#00685c}
#kvGroup{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:9px;margin-top:10px}
#kvGroup button{min-width:0;text-align:left;padding:8px 10px}
#kvGroup button[aria-pressed=true]{background:#ebf8f4;color:var(--teal);box-shadow:inset 0 0 0 1px var(--teal)}
#kvGroup small{display:block}#kvGroup canvas{width:100%;height:66px;display:block}
#metrics{padding:9px 12px;background:#f1f6fa;font-size:13px;color:var(--sub);border-radius:7px;margin-top:9px}
footer p+p{margin-top:5px}footer{padding:0 5px}.wide{margin:6px 0 2px}
@media(max-width:1130px){.pair{grid-template-columns:1fr}#kvGroup{grid-template-columns:repeat(3,minmax(0,1fr))}#plot{height:285px}}
@media(max-width:630px){.card{padding:10px}#kvGroup{grid-template-columns:repeat(2,minmax(0,1fr))}#legend{gap:4px}
#legend button{padding:6px 4px;font-size:12px}#legend b{font-size:14px}#legend small{font-size:11px}
.flex,.between{gap:6px}#plot{height:235px}td,th{font-size:12px;padding:0 5px}#scrub{gap:6px}#scrub button{font-size:12px;padding:5px}
h2{font-size:16px}#links button,.compact button{font-size:12px;padding:4px 6px}}
</style></head>
<body><main>
<header>
<div class="between"><div><strong>0.8B　/　Partial RoPE　/　20 层 × 24 头</strong>
<h1>RoPE 分数随距离如何变化？</h1></div>
<span class="mono">F(d) = Σᵢ [ Āᵢ cos(θᵢd) + B̄ᵢ sin(θᵢd) ] / √128</span></div>
<p class="muted wide">固定每个头在全部可见位置对上的平均系数，只改变相对距离 d。曲线仅含旋转的 32 维，未计入 96 维 NoPE。<strong>曲线峰值不代表真实注意力最高的位置。</strong></p>
</header>
<nav class="card">
<div class="between">
<div class="flex"><label>层 <select id="layers"></select></label><label>查询头 <select id="queries"></select></label>
<div class="flex"><span id="kvLabel" class="muted"></span><div id="peers" class="buttons compact"></div></div>
<label class="muted"><input type="checkbox" id="policy">切换头时固定 i</label></div>
<div class="flex"><span class="muted">全局层</span><div id="global" class="buttons compact"></div></div>
</div><div class="sep"></div>
<div class="flex"><b class="guide">重点观察</b><div class="buttons" id="links"></div></div>
</nav>
<div class="pair">
<article class="card">
<div class="between"><h2 id="chartTitle"></h2><div class="buttons compact" id="spans"></div></div>
<div id="legend"></div>
<div id="canvasBox"><canvas id="plot" aria-label="按整数距离绘制的合成、单频和去掉该项的分数曲线"></canvas><canvas id="cursor" aria-hidden="true"></canvas></div>
<div id="scrub"><label>d = <input type="number" step="1" min="0" id="dist" value="0"></label>
<input type="range" step="1" min="0" id="slider" aria-label="相对距离 d">
<button id="jump">定位合成峰</button><button id="save">导出 CSV</button></div>
<p class="hint">移动指针或拖动滑块查看分数。点选上方数值框显示或隐藏曲线。峰位按完整窗口中的整数距离计算，缩放时保持不变。单项若横跨多个周期，整数最大值可能出现在后续周期，更接近该周期的连续峰位。</p>
<div id="metrics"></div>
</article>
<article class="card">
<div class="between"><h2>逐频分解</h2><div id="columns" class="buttons compact"></div></div>
<div class="wrap"><table><thead id="head"></thead><tbody id="body"></tbody></table></div>
<p id="plane" class="muted"></p>
<p class="hint">点选一行切换频率。振幅表用绿色标出最大的未缩放 Cᵢ。最右列是在当前 d 处除以 √128 后的单项分数。切换头时默认选中振幅最大项。</p>
</article>
</div>
<section class="card">
<div class="between"><h2 id="groupTitle"></h2><span class="muted">六头共用坐标范围。橙点标出完整窗口中合成分数最高的位置。点击切换查询头。</span></div>
<div id="kvGroup"></div></section>
<footer>
<p><strong>怎么读</strong>　d = m − n，0 表示查询位置本身，1 表示前一个 token。每层的 Q00–Q05、Q06–Q11、Q12–Q17、Q18–Q23 分别共享 KV0–KV3。SWA 的 d 从 0 到 512，全局层展示 0 到 16,383 的理论范围。仅在整数处计算，折线用于连接相邻点。</p>
<p><strong>测量口径</strong>　每个头对验证语料中同文档、因果可见的所有位置对等权求 Āᵢ 和 B̄ᵢ。Cᵢ = √(Āᵢ² + B̄ᵢ²)，aᵢ 取 atan2(B̄ᵢ, Āᵢ) 归入 (0, 2π] 后除以 θᵢ，ρᵢ = Cᵢ / E[C]。第 i 项也可以写成 Cᵢ cos(θᵢ(d − aᵢ)) / √128。aᵢ 可以超出窗口。</p>
<p><strong>解释边界</strong>　真实 Q、K 会随文本和位置变化。F(d) 没有在每个距离重新求均值，也没有加 NoPE 或做 softmax。“去掉”只从合成分数减去所选项，不涉及改权重或重新前向。SWA 附加的实测数据来自逐对内积分解，NoPE 绝对份额为 Σ|N| / (Σ|N| + Σ|R|)，其中 N 与 R 分别对应未旋转和旋转部分。换首位比例仅看至少有两个可选键的查询。</p>
</footer></main>
<script>
'use strict';
const {theta,heads}=__DATA__;
const el=id=>document.getElementById(id), seq=n=>Array.from({length:n},(_,k)=>k);
const pad=v=>String(v).padStart(2,'0'), name=(l,h)=>'L'+pad(l)+'Q'+pad(h);
const num=(v,n=6)=>String(+v.toPrecision(n)), pct=v=>(100*v).toFixed(2)+'%';
const cols=['#086caa','#ca5318','#7954b4'], shades=['#edf6fc','#fff4eb','#f5f0fc'];
const planes=seq(16), globalLayers=[4,8,12,16,20], normal=1/Math.sqrt(128);
const shortcuts=[[5,18,23,64],[2,20,23,15],[2,6,11,512],[7,9,9,512],[13,2,3,64],[18,6,11,64]];
const btn=(attr,v,text,on)=>`<button data-${attr}="${v}" aria-pressed="${on}">${text}</button>`;
let layer=5,h=18,i=4,end=64,d=0,coefficients=false,visible=[true,true,true];
let head,group,words,lines,peaks,maxC,extent,geometry;
const current=()=>name(layer,h), globalLayer=()=>layer%4===0;
const dataAt=h=>heads[(layer-1)*24+h], kv=()=>Math.floor(h/6);
function argmax(a){
  let p=0;for(let j=1;j<a.length;j++)if(a[j]>a[p])p=j;
  return p;
}
// Shared basis. Every integer distance is retained, including the global endpoints.
const basis=theta.map(t=>{
  const c=new Float64Array(16384),s=new Float64Array(16384);
  for(let x=0;x<c.length;x++){c[x]=Math.cos(t*x)*normal;s[x]=Math.sin(t*x)*normal}
  return [c,s];
});
function synthesize(row,extent){
  const total=new Float64Array(extent+1);
  row.f.forEach((f,j)=>{
    const [cos,sin]=basis[j],A=f[3],B=f[4];
    for(let x=0;x<=extent;x++)total[x]+=A*cos[x]+B*sin[x];
  });
  return total;
}
function single(row,j,x){
  const f=row.f[j],t=basis[j];
  return f[3]*t[0][x]+f[4]*t[1][x];
}
function recalc(){
  const total=group[h%6].total, one=total.map((_,x)=>single(head,i,x));
  lines=[total,one,total.map((v,x)=>v-one[x])];
  words=['16 项合成','仅 i = '+i,'去掉 i = '+i];
  peaks=lines.map(argmax);
}
function selectHead(l,q,span=end){
  const reuse=group&&layer===l&&kv()===Math.floor(q/6);
  layer=l;h=q;extent=globalLayer()?16383:512;end=Math.min(span,extent);
  head=dataAt(h);maxC=argmax(head.f.map(f=>f[0]));
  if(!el('policy').checked)i=maxC;
  if(!reuse)group=seq(6).map(k=>{
    const q=kv()*6+k,row=dataAt(q),total=synthesize(row,extent);
    return {q,total,peak:argmax(total),top:argmax(row.f.map(f=>f[0]))};
  });
  recalc();d=peaks[0]<=end?peaks[0]:0;
  refresh();
}
function nav(){
  el('layers').value=layer;el('queries').value=h;
  el('kvLabel').textContent='同组 KV'+kv();
  el('peers').innerHTML=group.map(({q})=>btn('peer',q,'Q'+pad(q),h===q)).join('');
  el('global').innerHTML=globalLayers.map(l=>btn('global',l,pad(l),l===layer)).join('');
  el('links').innerHTML=shortcuts.map(([l,lo,hi],k)=>btn('key',k,
    name(l,lo)+(hi===lo?'':'–'+pad(hi)),l===layer&&h>=lo&&h<=hi)).join('');
  el('chartTitle').textContent=current()+' · KV'+kv()+' · '+(globalLayer()?'全局':'SWA');
  const ranges=globalLayer()?[15,64,512,16383]:[15,64,512];
  el('spans').innerHTML=ranges.map(v=>btn('span',v,'0–'+v.toLocaleString('en-US'),end===v)).join('');
  el('columns').innerHTML=btn('cols','summary','振幅和相位',!coefficients)+btn('cols','coeff','平均系数',coefficients);
  el('legend').innerHTML=words.map((label,k)=>`<button data-line="${k}" aria-pressed="${visible[k]}" style="--color:${cols[k]};--shade:${shades[k]}">${label}<b id="v${k}"></b><small>全程峰位 d = ${peaks[k]}</small></button>`).join('');
  el('slider').max=end;el('dist').max=extent;
  const n=`<b>${head.n.toLocaleString('en-US')} 个可见位置对</b>`;
  if(head.part){
    const [share,changed,err]=head.part;
    el('metrics').innerHTML=n+`　·　逐对实测 NoPE 绝对份额 <b>${pct(share)}</b>，固定 Q、K 后去掉 NoPE，<b>${pct(changed)}</b> 的查询更换最高分键。保留实际 NoPE，用 F(d) 替代旋转部分的相对均方根误差为 <b>${pct(err)}</b>。`;
  }else{
    el('metrics').innerHTML=n+'　·　全局层未提供逐头 NoPE 份额。图中保留全部整数点，缩放到 0–512、0–64 或 0–15 可辨别局部细节。';
  }
}
function drawTable(){
  const labels=coefficients?['i','Āᵢ','B̄ᵢ','E[C]','周期']:['i','θᵢ','Cᵢ','aᵢ','ρᵢ'];
  el('head').innerHTML='<tr>'+labels.map(v=>'<th>'+v+'</th>').join('')+'<th id="contrib"></th></tr>';
  el('body').innerHTML=head.f.map(([C,a,rho,A,B,M],j)=>{
    const t=theta[j],vals=coefficients?[A,B,M,2*Math.PI/t]:[t,C,a,rho];
    const cells=vals.map((v,c)=>{
      const bar=!coefficients&&c===1?` class="bar ${j===maxC?'big':''}" style="--width:${100*C/head.f[maxC][0]}%;--tint:${j===maxC?'#88d8c5':'#d6eafa'}"`:'';
      return `<td${bar} title="${v}">${num(v,c===3?5:6)}</td>`;
    }).join('');
    return `<tr data-plane="${j}" class="${j===i?'selected':''}"><td>${btn('plane',j,j,j===i)}</td>${cells}<td id="c${j}"></td></tr>`;
  }).join('');
  const [C,a,rho,A,B]=head.f[i],period=2*Math.PI/theta[i];
  el('plane').innerHTML=`<strong>i = ${i}</strong>　坐标 (${i}, ${i+16})　·　周期 ${num(period)} token　·　aᵢ = ${num(a)}，上一峰位 ${num(a-period)}。`;
}
function drawGroup(){
  el('groupTitle').textContent=`第 ${layer} 层 · 共享 KV${kv()} 的六个头（d = 0–${end}）`;
  el('kvGroup').innerHTML=group.map(({q,peak,top},k)=>`<button data-q="${q}" aria-pressed="${q===h}"><b>Q${pad(q)}</b>　峰位 ${peak}<canvas id="mini${k}" aria-hidden="true"></canvas><small>最大振幅 i = ${top}</small></button>`).join('');
}
function scaleCanvas(node){
  const r=window.devicePixelRatio||1,w=node.clientWidth,h=node.clientHeight;
  if(!w||!h)return null;
  if(node.width!==Math.round(w*r)||node.height!==Math.round(h*r)){
    node.width=Math.round(w*r);node.height=Math.round(h*r);
  }
  const ctx=node.getContext('2d');ctx.setTransform(r,0,0,r,0,0);ctx.clearRect(0,0,w,h);
  return {ctx,w,h};
}
function bounds(series){
  let low=Infinity,high=-Infinity;
  for(const a of series)for(let j=0;j<=end;j++){low=Math.min(low,a[j]);high=Math.max(high,a[j])}
  const pad=Math.max((high-low)*.08,.00001);
  return [low-pad,high+pad];
}
function stroke(ctx,x1,y1,x2,y2,color){
  ctx.strokeStyle=color;ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke();
}
function mark(ctx,x,y,c,r=3.7){
  ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fillStyle=c;ctx.fill();
  ctx.strokeStyle='#fff';ctx.lineWidth=1.2;ctx.stroke();
}
function trace(ctx,a,X,Y,color,w){
  ctx.strokeStyle=color;ctx.lineWidth=w;ctx.lineJoin='round';ctx.beginPath();
  ctx.moveTo(X(0),Y(a[0]));
  for(let x=1;x<=end;x++)ctx.lineTo(X(x),Y(a[x]));
  ctx.stroke();
}
function miniPlots(){
  const [lo,hi]=bounds(group.map(obj=>obj.total));
  group.forEach(({total,peak,q},k)=>{
    const box=scaleCanvas(el('mini'+k));if(!box)return;
    const {ctx,w,h:height}=box,X=x=>4+(w-8)*x/end,Y=v=>4+(height-8)*(hi-v)/(hi-lo);
    if(hi>0&&lo<0)stroke(ctx,0,Y(0),w,Y(0),'#ccd6dc');
    trace(ctx,total,X,Y,q===h?'#00685c':'#477a98',end>512?.7:1.4);
    if(peak<=end)mark(ctx,X(peak),Y(total[peak]),'#c45121',3.2);
  });
}
function plot(){
  const box=scaleCanvas(el('plot'));if(!box)return;
  const {ctx,w,h}=box,left=50,right=w-22,top=14,bottom=h-35;
  const [lo,hi]=bounds(lines.filter((_,k)=>visible[k]));
  const X=x=>left+x/end*(right-left),Y=y=>top+(hi-y)/(hi-lo)*(bottom-top);
  geometry={left,right,top,bottom,X,Y};
  ctx.font='12px Menlo,Consolas,monospace';ctx.textAlign='right';ctx.textBaseline='middle';
  const raw=(hi-lo)/5,order=10**Math.floor(Math.log10(raw));
  const inc=[1,2,2.5,5,10].find(t=>t*order>=raw)*order;
  for(let j=Math.ceil(lo/inc);j<=Math.floor(hi/inc);j++){
    const yt=Y(j*inc);stroke(ctx,left,yt,right,yt,j===0?'#9aaebd':'#e1e9ee');
    ctx.fillStyle='#526c7b';ctx.fillText(num(j*inc,4),left-7,yt);
  }
  const tickStep=end===15?(w>=540?1:3):end===64?(w>=480?8:16):end===512?(w>=510?64:128):(w>=560?2048:4096);
  const ticks=[];for(let x=0;x<=end-tickStep*.5;x+=tickStep)ticks.push(x);ticks.push(end);
  ctx.fillStyle='#526c7b';ctx.textAlign='center';
  for(const t of ticks){stroke(ctx,X(t),bottom,X(t),bottom+4,'#acbdca');ctx.fillText(t,X(t),bottom+16)}
  stroke(ctx,left,bottom,right,bottom,'#b7c9d3');
  for(const k of [2,1,0])if(visible[k]){
    const a=lines[k];ctx.setLineDash(k===2&&end<=512?[5,4]:[]);
    trace(ctx,a,X,Y,cols[k],end>512?.9:k===0?2.5:1.75);
    ctx.setLineDash([]);
    if(end===15)for(let x=0;x<=end;x++)mark(ctx,X(x),Y(a[x]),cols[k],2.9);
    if(peaks[k]<=end)mark(ctx,X(peaks[k]),Y(a[peaks[k]]),cols[k],4.1);
  }
}
function readout(){
  el('dist').value=d;el('slider').value=d;
  el('contrib').textContent='d = '+d;
  for(const j of planes){
    const v=single(head,j,d),cell=el('c'+j);
    cell.textContent=v.toFixed(4);cell.className=v<0?'negative':'positive';cell.title=v;
  }
  for(let k=0;k<3;k++){
    const cell=el('v'+k);cell.textContent=lines[k][d].toFixed(4);cell.title=lines[k][d];
  }
  const box=scaleCanvas(el('cursor'));if(!box||!geometry)return;
  const {ctx,w}=box,{top,bottom,X,Y}=geometry,x=X(d);
  ctx.setLineDash([3,3]);stroke(ctx,x,top,x,bottom,'#455e74');ctx.setLineDash([]);
  for(let k=2;k>=0;k--)if(visible[k])mark(ctx,x,Y(lines[k][d]),cols[k],4.6);
  const label='d = '+d;ctx.font='12px Menlo,Consolas,monospace';
  const bw=ctx.measureText(label).width+12,lx=Math.max(0,Math.min(x-bw/2,w-bw));
  ctx.fillStyle='#1c3b4e';ctx.fillRect(lx,bottom+3,bw,23);ctx.fillStyle='white';
  ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(label,lx+bw/2,bottom+15);
}
function render(){plot();miniPlots();readout()}
function refresh(){nav();drawTable();drawGroup();render()}
function setD(v){
  if(!Number.isFinite(v))return;
  d=Math.max(0,Math.min(extent,Math.round(v)));
  if(d>end){end=d<=64?64:d<=512?512:extent;refresh()}else readout();
}
function selectI(j){i=j;recalc();nav();drawTable();plot();readout()}
function pointer(ev){
  if(!geometry)return;
  const {left,right}=geometry,offset=ev.clientX-el('plot').getBoundingClientRect().left;
  setD(Math.round(Math.max(0,Math.min(1,(offset-left)/(right-left)))*end));
}
el('plot').addEventListener('pointermove',pointer);
el('plot').addEventListener('pointerdown',pointer);
el('slider').oninput=e=>setD(+e.target.value);
el('dist').onchange=e=>setD(+e.target.value);
el('dist').onkeydown=e=>{if(e.key==='Enter')setD(+e.target.value)};
el('jump').onclick=()=>setD(peaks[0]);
el('layers').innerHTML=seq(20).map(k=>`<option value="${k+1}">${pad(k+1)} · ${(k+1)%4===0?'全局':'SWA'}</option>`).join('');
el('queries').innerHTML=seq(24).map(k=>`<option value="${k}">Q${pad(k)} · KV${Math.floor(k/6)}</option>`).join('');
el('layers').onchange=e=>{const l=+e.target.value;selectHead(l,h,l%4===0?16383:512)};
el('queries').onchange=e=>selectHead(layer,+e.target.value);
document.addEventListener('click',e=>{
  const node=e.target.closest('button,tr[data-plane]');if(!node)return;
  const key=Object.keys(node.dataset)[0];if(!key)return;
  const value=node.dataset[key],v=+value;
  if(key==='plane')selectI(v);
  if(key==='cols'){coefficients=value==='coeff';nav();drawTable();readout()}
  if(key==='q'||key==='peer')selectHead(layer,v);
  if(key==='key'){const [l,lo,hi,r]=shortcuts[v];selectHead(l,lo,r)}
  if(key==='global')selectHead(v,h,16383);
  if(key==='span'){end=v;d=d<=end?d:peaks[0]<=end?peaks[0]:0;refresh()}
  if(key==='line'){
    if(visible[v]&&visible.filter(Boolean).length===1)visible.fill(true);
    else visible[v]=!visible[v];
    nav();plot();readout();
  }
  if(node.tagName==='BUTTON')document.querySelector(`button[data-${key}="${value}"]`)?.focus({preventScroll:true});
});
el('save').onclick=()=>{
  const records=['layer,head,kv_head,d,selected_i,F,only_i,without_i,'+planes.map(j=>'f_'+j).join(',')];
  for(let x=0;x<=extent;x++)records.push([layer,h,kv(),x,i,...lines.map(a=>a[x]),...planes.map(j=>single(head,j,x))].join(','));
  const url=URL.createObjectURL(new Blob([records.join('\n')+'\n'],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');a.href=url;a.download=current()+'_i'+i+'_fixed_rope.csv';a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
};
window.addEventListener('resize',render);
// Optional fragment for sharing a head, e.g. #layer=5&head=18&i=4&end=64&d=12.
function init(){
  const p=new URLSearchParams(location.hash.slice(1));
  const pick=(key,lo,hi,def)=>{const v=Number(p.get(key));return p.has(key)&&Number.isInteger(v)&&v>=lo&&v<=hi?v:def};
  const l=pick('layer',1,20,5),q=pick('head',0,23,18),r=pick('end',15,16383,0);
  const initial=shortcuts.find(([a,b,c])=>a===l&&q>=b&&q<=c);
  el('policy').checked=false;
  selectHead(l,q,[15,64,512,16383].includes(r)?r:l%4===0?16383:initial?.[3]??512);
  if(p.has('i'))selectI(pick('i',0,15,i));
  if(p.has('d'))setD(pick('d',0,extent,d));
}
window.addEventListener('hashchange',init);
init();
</script></body></html>
'''


def main():
    payload = json.dumps(load_data(), allow_nan=False, separators=(",", ":"))
    target = ROOT / "index.html"
    target.write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")
    print(f"Built {target} ({target.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
