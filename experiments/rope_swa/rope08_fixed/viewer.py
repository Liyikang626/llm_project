"""Rebuild the single-file 0.8B fixed-QK explorer. Requires NumPy only to build."""
import base64
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def payload(root):
    with (root / "data/pairs.csv").open(encoding="utf-8-sig", newline="") as src:
        pairs = list(csv.DictReader(src))
    labels = [p["pair_id"] for p in pairs]
    if labels != [f"P{i:03d}" for i in range(1, 109)]:
        raise ValueError("Expected P001 to P108 in order")
    distances = np.array([int(p["distance"]) for p in pairs])
    np.testing.assert_array_equal(distances, [int(p["m"])-int(p["n"]) for p in pairs])
    with np.load(root / "data/coeff.npz", allow_pickle=False) as z:
        A, B, theta = (z[k] for k in ("A", "B", "theta"))
        for arr in (A, B):
            if arr.shape != (110, 20, 24, 16) or not np.isfinite(arr).all():
                raise ValueError("Missing or invalid coefficient")
            np.testing.assert_allclose(arr[108], arr[:108].mean(axis=0), atol=1e-12)
        np.testing.assert_allclose(theta, 100000.**(-np.arange(16)/16), rtol=1e-13)
        if "labels" in z:
            np.testing.assert_array_equal(z["labels"][:108], labels)
        if "reference" in z:
            phase = distances[:, None, None, None]*theta
            check = (A[:108]*np.cos(phase)+B[:108]*np.sin(phase)).sum(axis=-1)
            error = np.max(np.abs(check-z["reference"]))
            print(f"Checked {check.size:,} original distances, maximum error {error:.3g}")
            np.testing.assert_allclose(check, z["reference"], rtol=0, atol=1e-9)

    # One block per (pair, layer), with 24 heads of [A0..A15, B0..B15].
    blocks = np.ascontiguousarray(np.concatenate([A, B], axis=-1), dtype="<f8")
    flags = root / "pair_flags.csv"
    if flags.exists():
        with flags.open(encoding="utf-8-sig", newline="") as src:
            selected = [r["pair_id"] for r in csv.DictReader(src) if r["use_in_mean90"] == "1"]
        mask = np.isin(labels, selected)
        if mask.sum() != 90:
            raise ValueError("Expected 90 selected pairs")
        blocks = np.concatenate([blocks, blocks[:108][mask].mean(0, keepdims=True)]).astype("<f8", copy=False)
    encoded = [base64.b64encode(plane).decode("ascii") for plane in blocks.reshape(-1, 24, 32)]
    data = dict(pairs=pairs, theta=theta.tolist(), blocks=encoded)
    return json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")


HTML = r'''<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>0.8B · 固定 Q、K 的 RoPE 距离曲线</title>
<style>
:root{--ink:#142e43;--muted:#536c7e;--line:#d6e2e9;--teal:#006e60;--navy:#075b93;--mono:Menlo,Consolas,monospace}
*{box-sizing:border-box}body{margin:0;background:#f4f7f9;color:var(--ink);font:14px/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1650px;padding:0 clamp(10px,2.3vw,40px) 32px;margin:auto}
header{border-top:4px solid var(--teal);padding:15px 0 12px}
h1,h2,p{margin:0}h1{font-size:clamp(22px,2vw,30px);letter-spacing:-.025em}h2{font-size:18px}
strong{color:var(--teal)}small,.muted,footer{font-size:13px;color:var(--muted)}.mono{font-family:var(--mono)}
.flex,.between,.buttons{display:flex;align-items:center;flex-wrap:wrap;gap:6px 12px}.between{justify-content:space-between}.buttons{gap:4px}
button,input,select{font:inherit;color:inherit}
button,select,input[type=number]{border:1px solid #c9d8e0;background:#fff;padding:5px 9px;border-radius:6px}
button,select,label,input[type=range],input[type=checkbox]{cursor:pointer}input{accent-color:var(--teal)}
button:hover,select:hover{border-color:var(--teal)}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #2892bc;outline-offset:1px}
button:disabled,select:disabled{cursor:default;color:#83939d;background:#edf2f4}
button[aria-pressed=true],button.primary{color:white;background:var(--teal);border-color:var(--teal)}
button.primary:hover{background:#02584d}
nav{padding:13px 16px;border:1px solid var(--line);border-radius:11px;background:#fff}
#layers{display:grid;grid-template-columns:repeat(20,minmax(0,1fr));gap:4px;flex:1}
#layers button{font:600 13px var(--mono);padding:7px 0}
#layers .global:not([aria-pressed=true]){color:#644694;background:#f1eef9;border-color:#dad1ea}
#filters{margin-top:10px}.tokenSelect{flex:1;display:flex;gap:4px;min-width:260px}
#pair{min-width:0;flex:1;max-width:100%}
#meta{font-size:13px;line-height:1.7;padding:6px 10px;margin-top:9px;border-radius:6px;background:#eef5f7;overflow-wrap:anywhere}
#meta code{font-family:var(--mono);color:#005f66;font-size:14px;font-weight:600}
#toolbar{padding:12px 1px 8px}.buttons button{font-size:13px;padding:5px 8px}
#board{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:8px}
#board button{position:relative;min-width:0;text-align:left;display:block;border-color:var(--line);padding:8px 10px 6px;border-radius:9px}
#board button:hover,#board button:focus{border-color:var(--teal);box-shadow:0 2px 8px #0d516212}
#board button.picked{border-color:var(--teal);box-shadow:inset 0 0 0 1px var(--teal)}
#board b{font:600 15px var(--mono)}#board small{font-size:12px}
#board .peak{color:#09597c;font-size:12px;font-weight:600}#board .read{font:12px var(--mono);color:#254c66}
.plot{display:block;position:relative}.plot canvas{width:100%;height:90px;display:block;touch-action:pan-y}
.plot canvas+canvas{position:absolute;inset:0;pointer-events:none}
#hoverInfo{min-height:23px;margin:4px 0 6px;color:var(--muted);font-size:13px}
.key{white-space:nowrap}.key:before{content:"";display:inline-block;vertical-align:middle;width:9px;height:9px;border-radius:50%;margin-right:4px;background:var(--navy)}
.real:before{background:#cb531d}.real{color:#9e451d}
footer{padding:12px 1px 0}footer p+p{margin-top:4px}
dialog{border:none;border-radius:15px;background:white;color:var(--ink);padding:0;width:min(1160px,96vw);max-width:96vw;max-height:94vh;box-shadow:0 16px 80px #102c4950}
dialog::backdrop{background:#122c42a8}
dialog>header{position:sticky;top:0;background:white;z-index:1;padding:12px 17px 11px;border-bottom:1px solid var(--line)}
.detail{padding:13px 17px 18px}.detail .plot canvas{height:clamp(220px,33vh,380px);cursor:crosshair}
#detailMeta{margin-top:4px;font-size:13px;overflow-wrap:anywhere}
#detailRange{margin-bottom:8px}#peakInfo{color:var(--teal);font-weight:600}
#inspect{display:flex;align-items:center;gap:10px;padding-top:8px;border-top:1px solid var(--line)}
#slider{flex:1;width:0;min-width:60px}#distance{width:87px;font-family:var(--mono)}
#result{font:600 18px var(--mono);color:#005b87;min-width:120px;text-align:right}
#freqbox{margin-top:13px;overflow:auto;border:1px solid var(--line);border-radius:9px}
table{width:100%;border-spacing:0;font:13px/1.35 var(--mono);text-align:right;white-space:nowrap}
th,td{padding:5px 12px;border-bottom:1px solid #e8eef1}th{font:600 13px -apple-system,"PingFang SC",sans-serif;background:#edf4f7;color:#38556b}
th:first-child,td:first-child{text-align:center}tr:nth-child(even){background:#f8fbfc}tr:last-child td{border-bottom:0}tbody tr:hover{background:#e8f6f4}
.bar{background:linear-gradient(90deg,#c2e7e0 var(--p),transparent var(--p))}td:last-child{font-weight:600;color:#005d87}
#freqnote{margin-top:7px}#back{font-size:19px;padding:1px 10px}
@media(min-width:1450px){.plot canvas{height:105px}}
@media(max-width:1160px){#board{grid-template-columns:repeat(4,minmax(0,1fr))}}
@media(max-width:855px){#board{grid-template-columns:repeat(3,minmax(0,1fr))}#layers{grid-template-columns:repeat(10,1fr)}.headrow{display:block}.headrow b{display:block;margin-bottom:5px}}
@media(max-width:620px){#board{grid-template-columns:repeat(2,minmax(0,1fr));gap:6px}#board button{padding:6px}#board small{font-size:11px}
nav{padding:10px}.mono{font-size:12px}.buttons button{padding:4px 6px;font-size:12px}
#inspect{flex-wrap:wrap}.detail{padding:9px}dialog>header{padding:9px}h2{font-size:16px}
#result{font-size:16px}td,th{padding:5px 7px}}
</style></head>
<body><main>
<header>
<div class="between"><div><strong>0.8B　/　Partial RoPE　/　32 维旋转内积</strong>
<h1>固定 Q、K，改变相对距离</h1></div>
<div class="mono">qᵀR<sub>−d</sub>k = Σᵢ [Aᵢ cos(θᵢd) + Bᵢ sin(θᵢd)]</div></div>
<p class="muted">横轴 d = m − n。固定旋转前的向量，只改变旋转角。虚拟距离上的分数不表示模型实际分配的注意力权重。</p>
</header>
<nav>
<div class="flex headrow"><b>层号</b><div id="layers"></div></div>
<div id="filters" class="flex">
<div class="buttons" id="sources"></div>
<div class="tokenSelect">
<button id="prev" title="上一对" aria-label="上一对">‹</button>
<select id="pair" aria-label="选择固定 token 对"></select>
<button id="next" title="下一对" aria-label="下一对">›</button>
</div>
</div><div id="meta" aria-live="polite"></div>
</nav>
<div id="toolbar" class="between">
<div class="flex"><h2 id="title"></h2><div class="buttons" id="ranges"></div></div>
<div class="flex"><label><input id="same" type="checkbox">统一纵轴</label><select id="head" aria-label="选择查询头"></select><button id="open" class="primary">放大单头</button></div>
</div>
<div id="hoverInfo" class="between"><div class="flex" id="key"></div><span id="hover"></span></div>
<div id="board"></div>
<footer>
<p><strong>读图</strong>　点击任意小图放大。移动指针可以在所有头的同一距离读数。默认纵轴按头单独设定，勾选「统一纵轴」可直接比较振幅。峰位按当前显示范围内的全部整数距离求最大值，并列时取最小距离。</p>
<p><strong>范围</strong>　紫色层号为全局层，完整范围是 0–16,383。其余局部层的完整范围是 0–512。横轴为虚拟扫距，不代表在原文中移动 token 后重新计算。图中只计算坐标 (i, i+16) 组成的 16 个旋转平面。</p>
<p><strong>均值</strong>　先平均 Aᵢ 和 Bᵢ，再合成距离曲线。平均后不再对应一对具体 token，也没有单一的原始距离。</p>
</footer></main>
<dialog id="dialog" aria-labelledby="detailTitle">
<header><div class="between"><h2 id="detailTitle"></h2>
<div class="buttons"><button id="prevHead">上一头</button><button id="nextHead">下一头</button><button id="save" class="primary">下载单头 CSV</button><button id="back" aria-label="关闭放大图">×</button></div></div>
<p class="muted" id="detailMeta"></p></header>
<div class="detail">
<div class="between" id="detailRange"><div class="buttons" id="zoom"></div><div id="peakInfo"></div></div>
<div class="plot"><canvas id="large" aria-label="旋转内积的逐距离分数"></canvas><canvas id="overlay" aria-hidden="true"></canvas></div>
<div id="inspect"><label>d = <input id="distance" type="number" min="0"></label><input type="range" id="slider" min="0" step="1" aria-label="相对距离"><button id="jumpPeak">定位峰值</button><button id="jumpReal">原始距离</button><span id="result"></span></div>
<div id="freqbox"><table><thead><tr><th>i</th><th>θᵢ</th><th>周期 / token</th><th>Aᵢ</th><th>Bᵢ</th><th>Cᵢ</th><th>aᵢ / token</th><th id="valueAt"></th></tr></thead><tbody id="freq"></tbody></table></div>
<p class="muted" id="freqnote">Cᵢ = √(Aᵢ² + Bᵢ²)。aᵢ 取单项相位对应的最小严格正距离，零振幅时记为「—」。CSV 含本头完整范围内的每个整数距离、合成分数及 16 项贡献。</p>
</div></dialog>
<script>
'use strict';
const {pairs,theta,blocks}=__DATA__;
const el=id=>document.getElementById(id),seq=n=>Array.from({length:n},(_,i)=>i);
const pad=v=>String(v).padStart(2,'0'),fmt=(v,n=6)=>Number.isFinite(v)?String(+v.toPrecision(n)):'—';
const token=s=>s.replaceAll(' ','␠').replaceAll('\n','↵').replaceAll('\t','⇥');
const text=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const btn=(key,v,label,on,cls='')=>`<button data-${key}="${v}" class="${cls}" aria-pressed="${on}">${label}</button>`;
const modes={108:'108 对等权均值',109:'全部可见对均值'};
if(blocks.length===2220)modes[110]='筛选后 90 对';
const hs=seq(24),ids=seq(16),navy='#075b93',rust='#cb531d';
const basis=theta.map(t=>{
  const c=new Float64Array(16384),s=new Float64Array(16384);
  for(let x=0;x<=16383;x++){c[x]=Math.cos(t*x);s[x]=Math.sin(t*x)}
  return [c,s];
});
let layer=1,source=0,lastPair=0,head=0,end=512,d=1,ab,curves,peaks,spans,shared,real,geos=[],zoomGeo;
const full=()=>layer%4===0?16383:512, name=()=>source<108?pairs[source].pair_id:modes[source];
function decode(index){
  const s=atob(blocks[index]),bytes=new Uint8Array(s.length);
  for(let j=0;j<s.length;j++)bytes[j]=s.charCodeAt(j);
  const v=new DataView(bytes.buffer);
  return Float64Array.from(seq(24*32),j=>v.getFloat64(8*j,true));
}
function evaluate(){
  ab=decode(source*20+layer-1);
  real=source<108?+pairs[source].distance:null;
  const n=full()+1;
  curves=hs.map(h=>{
    const y=new Float64Array(n);
    for(const j of ids){
      const [cs,sn]=basis[j],A=ab[h*32+j],B=ab[h*32+16+j];
      for(let x=0;x<n;x++)y[x]+=A*cs[x]+B*sn[x];
    }
    return y;
  });
}
function term(h,j,x){return ab[h*32+j]*basis[j][0][x]+ab[h*32+16+j]*basis[j][1][x]}
function peak(a,right){
  let p=0,min=a[0];
  for(let x=1;x<=right;x++){if(a[x]>a[p])p=x;if(a[x]<min)min=a[x]}
  return {p,max:a[p],min};
}
function bounds(){
  peaks=curves.map(a=>peak(a,end));
  shared={min:Math.min(...peaks.map(b=>b.min)),max:Math.max(...peaks.map(b=>b.max))};
}
function build(){
  el('pair').innerHTML=pairs.map((p,k)=>`<option value="${k}">${p.pair_id}　${text(token(p.q_text))} ← ${text(token(p.k_text))}　·　${text(p.category)}　·　d = ${p.distance}</option>`).join('');
  el('head').innerHTML=hs.map(h=>`<option value="${h}">Q${pad(h)} / KV${Math.floor(h/6)}</option>`).join('');
  el('board').innerHTML=hs.map(h=>`<button data-head="${h}" aria-label="查看 Q${pad(h)}">
     <span class="between"><b>Q${pad(h)}</b><small>KV${Math.floor(h/6)}</small><span class="peak" id="peak${h}"></span></span>
     <span class="plot"><canvas id="plot${h}"></canvas><canvas id="cursor${h}" aria-hidden="true"></canvas></span>
     <span class="between"><small id="max${h}"></small><span class="read" id="val${h}"></span></span>
     </button>`).join('');
  for(const h of hs){
    const canvas=el('plot'+h);
    canvas.addEventListener('pointermove',e=>hover(e,h));
    canvas.addEventListener('pointerleave',resetReadout);
  }
}
function controls(){
  el('layers').innerHTML=seq(20).map(k=>btn('layer',k+1,pad(k+1),layer===k+1,(k+1)%4===0?'global':'')).join('');
  el('sources').innerHTML=btn('src',lastPair,'单对 token',source<108)+Object.keys(modes).map(k=>btn('src',k,modes[k],source===+k)).join('');
  el('pair').value=lastPair;
  el('prev').disabled=lastPair===0;el('next').disabled=lastPair===107;
  const p=pairs[lastPair];
  if(source<108){
    el('meta').innerHTML=`<strong>${p.pair_id}</strong>　Q<sub>m</sub> <code>${text(token(p.q_text))}</code>（m = ${p.m}，ID ${p.q_id}）
    ←　K<sub>n</sub> <code>${text(token(p.k_text))}</code>（n = ${p.n}，ID ${p.k_id}）　·　${text(p.source)} 第 ${p.row} 行　·　原始 d = ${real}　·　␠ 表示空格`;
  }else{
    el('meta').textContent=source===108?'将 108 对固定位置各自的 A、B 等权平均。每个距离都使用相同的 108 对，三种来源各占三分之一。':source===109?
      '按整批验证文本中同文档的可见位置对取 A、B 的均值，固定后扫距。每头共 '+(full()===512?'195,817,384':'658,159,463')+' 对。':'沿用分析表对重复区间的筛选规则，排除 Q 或 K 落在标记区间的 18 对，其余 90 对等权平均。';
  }
  el('title').textContent=`第 ${layer} 层 · ${full()===512?'SWA':'全局'} · 24 个头`;
  spans=full()===512?[16,512]:[16,512,16383];
  const ranges=spans.map(v=>btn('range',v,'0–'+v.toLocaleString('en-US'),end===v)).join('');
  el('ranges').innerHTML=ranges;el('zoom').innerHTML=ranges;
  el('key').innerHTML=`<span class="key">当前范围峰位</span>`+(real===null?'':`<span class="key real">原始 d = ${real}${real>end?'（范围外）':''}</span>`)+
    `<span>${el('same').checked?'纵轴统一':'纵轴按头设定'}　·　横轴 d = 0–${end}</span>`;
  el('hover').textContent='悬停同步读数，点击放大';
  updateHead();
}
function updateHead(){
  el('head').value=head;
  for(const h of hs)el('board').children[h].classList.toggle('picked',h===head);
}
function setup(id){
  const node=el(id),w=node.clientWidth,h=node.clientHeight,r=window.devicePixelRatio||1;
  if(!w||!h)return null;
  if(node.width!==Math.round(w*r)||node.height!==Math.round(h*r)){
    node.width=Math.round(w*r);node.height=Math.round(h*r);
  }
  const ctx=node.getContext('2d');ctx.setTransform(r,0,0,r,0,0);ctx.clearRect(0,0,w,h);
  return {ctx,w,h};
}
function line(c,x,y,u,v,color){
  c.strokeStyle=color;c.lineWidth=1;c.beginPath();c.moveTo(x,y);c.lineTo(u,v);c.stroke();
}
function dot(c,x,y,r,color){
  c.fillStyle=color;c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fill();c.lineWidth=1.2;c.strokeStyle='#fff';c.stroke();
}
function frame(id,h,big=false){
  const box=setup(id);if(!box)return null;
  const {ctx:c,w,h:height}=box;
  const left=big?55:32,right=w-(big?25:8),top=big?14:9,bottom=height-(big?31:20);
  const {min,max}=big||!el('same').checked?peaks[h]:shared;
  const diff=max-min||1;
  const X=x=>left+(right-left)*x/end,Y=v=>bottom-(bottom-top)*(v-min)/diff;
  c.font=(big?'12':'10')+'px Menlo,Consolas,monospace';c.textBaseline='middle';c.textAlign='right';
  for(let j=0;j<=(big?4:1);j++){
    const v=min+j*diff/(big?4:1);
    line(c,left,Y(v),right,Y(v),'#e4eaef');c.fillStyle='#5f7482';c.fillText(fmt(v,big?5:3),left-4,Y(v),left-7);
  }
  if(min<0&&max>0)line(c,left,Y(0),right,Y(0),'#bfced9');
  const count=big?(w>575?8:4):(w>170?2:1);
  for(let j=0;j<=count;j++){
    const x=Math.round(end*j/count);c.textAlign=j===count?'right':j===0?'left':'center';
    c.fillStyle='#597084';c.fillText(x,X(x),bottom+(big?16:12));
  }
  const y=curves[h],p=peaks[h].p;
  if(real!==null&&real<=end){
    c.setLineDash([3,3]);line(c,X(real),top,X(real),bottom,'#de986e');c.setLineDash([]);
  }
  // Retain all integer vertices, even if several map to the same display pixel.
  c.lineJoin='round';c.lineWidth=end===16383?(big?1:.7):(big?2.1:1.45);c.strokeStyle=navy;
  c.beginPath();c.moveTo(X(0),Y(y[0]));for(let x=1;x<=end;x++)c.lineTo(X(x),Y(y[x]));c.stroke();
  if(end===16&&big)for(let x=0;x<=end;x++)dot(c,X(x),Y(y[x]),3.2,navy);
  dot(c,X(p),Y(y[p]),big?5.7:4.2,navy);
  if(real!==null&&real<=end)dot(c,X(real),Y(y[real]),big?3.8:2.9,rust);
  return {left,right,top,bottom,X,Y};
}
function draw(){
  for(const h of hs){
    geos[h]=frame('plot'+h,h);
    el('peak'+h).textContent='峰 d='+peaks[h].p;
    el('max'+h).textContent='最高 '+fmt(peaks[h].max,5);
  }
  resetReadout();
  if(el('dialog').open)detail();
}
function resetReadout(){
  el('hover').textContent='悬停同步读数，点击放大';
  for(const h of hs){
    setup('cursor'+h);
    const x=real??0;
    el('val'+h).textContent=(real===null?'d=0 ':'原始 ')+fmt(curves[h][x],5);
  }
}
function position(e,node,g){
  const dx=e.clientX-node.getBoundingClientRect().left;
  return Math.max(0,Math.min(end,Math.round((dx-g.left)*end/(g.right-g.left))));
}
function pointer(id,g,h,x){
  const box=setup(id);if(!box||!g)return;
  const {ctx}=box;
  line(ctx,g.X(x),g.top,g.X(x),g.bottom,'#338277');
  dot(ctx,g.X(x),g.Y(curves[h][x]),3.1,'#006e60');
}
function hover(e,h){
  if(!geos[h])return;
  const x=position(e,el('plot'+h),geos[h]);
  el('hover').textContent=`d = ${x}　·　Q${pad(h)} 内积 ${fmt(curves[h][x],8)}`;
  for(const q of hs){pointer('cursor'+q,geos[q],q,x);el('val'+q).textContent='d='+x+' '+fmt(curves[q][x],5)}
}
function select(l,k){
  if(k<108)lastPair=k;
  if((l%4===0)!==(layer%4===0))end=l%4===0?16383:512;
  layer=l;source=k;
  evaluate();bounds();controls();draw();
}
function range(r){
  if(!spans.includes(r))return;
  end=r;bounds();if(d>end)d=peaks[head].p;controls();draw();
}
function focusDistance(x){
  d=Math.round(Math.max(0,Math.min(full(),x)));
  if(d>end){range(d<=512?512:full());return}
  el('slider').value=d;el('distance').value=d;el('valueAt').textContent='d = '+d;
  el('result').textContent=fmt(curves[head][d],9);
  for(const j of ids){
    const v=term(head,j,d);
    el('f'+j).textContent=fmt(v,7);el('f'+j).title=v;
  }
  pointer('overlay',zoomGeo,head,d);
}
function detail(){
  el('detailTitle').textContent=`第 ${layer} 层　/　Q${pad(head)}　/　KV${Math.floor(head/6)}　·　${name()}`;
  el('detailMeta').textContent=el('meta').textContent;
  el('distance').max=full();el('slider').max=end;
  el('jumpReal').hidden=real===null;
  el('jumpReal').textContent='原始 d='+real;
  const p=peaks[head],all=peak(curves[head],full());
  el('peakInfo').textContent=`当前峰 d = ${p.p}，内积 ${fmt(p.max,8)}`+(end!==full()?`　·　全程峰 d = ${all.p}`:'');
  const c=ids.map(j=>Math.hypot(ab[head*32+j],ab[head*32+j+16])),maxC=Math.max(...c);
  el('freq').innerHTML=ids.map(j=>{
    const t=theta[j],A=ab[head*32+j],B=ab[head*32+j+16],phi=Math.atan2(B,A);
    const a=c[j]===0?null:(phi>0?phi:phi+2*Math.PI)/t;
    const cells=[j,t,2*Math.PI/t,A,B,c[j],a].map((v,k)=>{
      const bar=k===5?` class="bar" style="--p:${maxC?100*v/maxC:0}%"`:'';
      return `<td${bar} title="${v??'—'}">${fmt(v,7)}</td>`;
    }).join('');
    return `<tr>${cells}<td id="f${j}"></td></tr>`;
  }).join('');
  zoomGeo=frame('large',head,true);
  focusDistance(d);
}
function expand(q){
  head=q;updateHead();
  d=real!==null&&real<=end?real:peaks[head].p;
  if(!el('dialog').open)el('dialog').showModal();
  el('dialog').scrollTop=0;detail();
}
function signpost(k){if(k>=0&&k<108)select(layer,k)}
el('prev').onclick=()=>signpost(lastPair-1);
el('next').onclick=()=>signpost(lastPair+1);
el('pair').onchange=e=>signpost(+e.target.value);
el('head').onchange=e=>expand(+e.target.value);
el('open').onclick=()=>expand(head);
el('same').onchange=draw;
el('back').onclick=()=>el('dialog').close();
el('prevHead').onclick=()=>expand((head+23)%24);
el('nextHead').onclick=()=>expand((head+1)%24);
el('jumpPeak').onclick=()=>focusDistance(peaks[head].p);
el('jumpReal').onclick=()=>focusDistance(real);
el('slider').oninput=e=>focusDistance(+e.target.value);
el('distance').onchange=e=>focusDistance(+e.target.value);
el('distance').onkeydown=e=>{if(e.key==='Enter')focusDistance(+e.target.value)};
for(const event of ['pointerdown','pointermove'])el('large').addEventListener(event,e=>{
  if(zoomGeo)focusDistance(position(e,el('large'),zoomGeo));
});
document.addEventListener('click',event=>{
  const b=event.target.closest('button');if(!b)return;
  const data=b.dataset;
  if(data.layer)select(+data.layer,source);
  if(data.src)select(layer,+data.src);
  if(data.range)range(+data.range);
  if(data.head)expand(+data.head);
});
el('save').onclick=()=>{
  const label=source<108?pairs[source].pair_id:({108:'mean108',109:'visible',110:'mean90'})[source];
  const rows=['sample,layer,head,kv_head,d,original_distance,rope_dot,'+ids.map(j=>'i_'+j).join(',')];
  for(let x=0;x<=full();x++){
    rows.push([label,layer,head,Math.floor(head/6),x,real??'',curves[head][x],...ids.map(j=>term(head,j,x))].join(','));
  }
  const url=URL.createObjectURL(new Blob([rows.join('\n')+'\n'],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');a.href=url;
  a.download=label+'_L'+pad(layer)+'Q'+pad(head)+'_rope.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
function init(){
  const p=new URLSearchParams(location.hash.slice(1));
  const pair=p.get('pair')||'P001';
  const k=({mean108:108,visible:109,mean90:110})[pair]??pairs.findIndex(x=>x.pair_id===pair);
  const l=+p.get('layer');
  select(Number.isInteger(l)&&l>=1&&l<=20?l:1,Number.isInteger(k)&&k>=0&&k<blocks.length/20?k:0);
  if(p.has('end'))range(+p.get('end'));
  if(p.has('head')&&hs.includes(+p.get('head')))expand(+p.get('head'));
}
window.addEventListener('resize',draw);
window.addEventListener('hashchange',init);
build();init();
</script></body></html>
'''


def main():
    page = HTML.replace("__DATA__", payload(ROOT))
    target = ROOT / "index.html"
    target.write_text(page, encoding="utf-8")
    print(f"Built {target} ({target.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
