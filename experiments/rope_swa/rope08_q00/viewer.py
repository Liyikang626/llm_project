"""Build a self-contained, lossless distance explorer from qk.csv and data/rope.csv."""
import argparse
import base64
import csv
import json
import math
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HEADS = {f"L{layer:02d}Q{h:02d}": (layer, h) for layer in range(1, 21)
         for h in range(6 if layer == 1 else 1)}
N = 262289
FIELDS = ["n", "raw", "pre_raw", "nope", "rope", "prob", "top"] + [f"rot_{i}" for i in range(16)]


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        yield from csv.DictReader(src)


def pack(root):
    """Store each head independently as little-endian doubles, with no curve downsampling."""
    planes = {k: [None]*16 for k in HEADS}
    for row in rows(root / "data/rope.csv"):
        name = f"L{int(row['layer']):02d}Q{int(row['head']):02d}"
        if name not in HEADS:
            continue
        i = int(row["i"])
        t, c, a, rho, A, B, mean = vals = [
            float(row[k]) for k in ("theta", "C", "a", "rho", "A", "B", "mean_C")]
        if not (0 <= i < 16 and planes[name][i] is None and int(row["kv_head"]) == 0
                and math.isclose(t, 100000**(-i/16)) and 0 < a <= math.tau/t
                and math.isclose(c, rho*mean) and math.isclose(A, c*math.cos(t*a), abs_tol=1e-10)
                and math.isclose(B, c*math.sin(t*a), abs_tol=1e-10)):
            raise ValueError(f"Bad frequency row {name} {i}")
        planes[name][i] = vals

    values = {k: {} for k in HEADS}
    for r in rows(root / "qk.csv"):
        tag, d = r["label"], int(r["d"])
        if HEADS.get(tag) != (int(r["layer"]), int(r["head"])) or d in values[tag]:
            raise ValueError(f"Unexpected record {tag} {d}")
        fields = tuple(float(r[k]) for k in FIELDS)
        n, raw, pre, nope, rope, prob, top, *rot = fields
        if not (all(map(math.isfinite, fields)) and 0 < n <= N and n.is_integer()
                and 0 <= prob <= 1 and 0 <= top <= 1
                and math.isclose(math.fsum(rot), rope, abs_tol=1e-4, rel_tol=1e-6)
                and math.isclose(nope+rope, raw, abs_tol=1e-4, rel_tol=1e-6)
                and (d or math.isclose(raw, pre, abs_tol=1e-4))):
            raise ValueError(f"Inconsistent measurements for {tag} d={d}")
        values[tag][d] = fields

    data = {}
    for tag, (layer, h) in HEADS.items():
        raw_rows = values.pop(tag)
        size = len(raw_rows)
        if (size < 513 or size > 16384 or (layer % 4 and size != 513) or None in planes[tag]
                or set(raw_rows) != set(range(size))):
            raise ValueError(f"Incomplete records for {tag}")
        cols = list(zip(*(raw_rows[d] for d in range(size))))
        n = cols[0]
        if any(k != N for k in n[:513]) or any(a < b for a, b in zip(n, n[1:])):
            raise ValueError(f"Unexpected query counts for {tag}")
        if not all(math.isclose(math.fsum(col), 1., abs_tol=1e-5) for col in cols[5:7]):
            raise ValueError(f"Probability sum mismatch for {tag}")
        binary = b"".join(struct.pack(f"<{size}d", *col) for col in cols)
        data[tag] = dict(layer=layer, q=h, size=size, f=planes[tag],
                         blob=base64.b64encode(binary).decode("ascii"))
    return dict(n=N, fields=FIELDS, data=data)


HTML = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>0.8B · 各层 Q00 与第 1 层 KV0 查询头的实测内积</title>
<style>
:root{--ink:#152c43;--muted:#50677a;--line:#dce5ea;--teal:#006c60;--tint:#e2f4ef;--mono:Menlo,Consolas,monospace}
*{box-sizing:border-box}body{margin:0;background:#f3f7fa;color:var(--ink);font:14px/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1630px;margin:auto;padding:0 clamp(10px,2.6vw,42px) 32px}header{padding:16px 0 13px;border-top:4px solid var(--teal)}
h1,h2,h3,p{margin:0}h1{font-size:clamp(21px,2vw,29px);letter-spacing:-.025em}h2{font-size:18px}h3{font-size:15px}
small,.muted,footer{font-size:13px;color:var(--muted)}strong{color:var(--teal)}.mono{font-family:var(--mono)}
.flex,.between,.buttons{display:flex;flex-wrap:wrap;align-items:center;gap:6px 11px}.between{justify-content:space-between}.buttons{gap:4px}
.card{background:#fff;border:1px solid var(--line);border-radius:11px;padding:13px 16px;min-width:0;margin-bottom:12px}
.split{display:grid;grid-template-columns:minmax(0,1.33fr) minmax(535px,1fr);gap:12px;align-items:start}
button,input,select{font:inherit;color:inherit}button,input[type=number],select{border:1px solid #c7d6df;border-radius:6px;background:#fff;padding:4px 8px}
button,select,input[type=range],input[type=checkbox],label{cursor:pointer}button:hover,select:hover{border-color:var(--teal)}
button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #3988c6;outline-offset:1px}
button[aria-pressed=true]{background:var(--teal);color:white;border-color:var(--teal)}
input[type=checkbox],input[type=range]{accent-color:var(--teal)}input[type=number]{width:76px;font:14px var(--mono)}
#heads{gap:6px}#heads button{min-width:75px;padding:6px 10px;font-weight:600}#heads small{display:block;font:12px var(--mono)}
#heads button[aria-pressed=true] small{color:#ebfffa}
.compact button,select{font-size:13px}.note{margin-top:7px;line-height:1.55}
#range{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
#selector{display:flex;align-items:center;gap:7px;flex-wrap:wrap;margin-top:8px}
#slider{flex:1;min-width:95px;width:0}
.frame{position:relative}.frame canvas{display:block;width:100%;height:267px;touch-action:pan-y;cursor:crosshair}
.frame .cursor{position:absolute;inset:0;pointer-events:none}.frame.short canvas{height:145px}
.legend{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:5px;margin:9px 0 3px}
.legend button{color:var(--ink);font-size:12px;text-align:left;background:white;border-color:#d5e0e7;min-width:0;padding:5px 7px}
.legend button[aria-pressed=true]{border-top:3px solid var(--c);padding-top:3px;background:var(--wash)}
.legend b{display:block;font:600 15px var(--mono);margin-top:2px;color:var(--c)}
.legend button[aria-pressed=false]{color:#5f7484;background:#f6f8fa}
.legend button[aria-pressed=false] b{color:#627585}
.dot{display:inline-block;vertical-align:middle;width:12px;border-top:3px solid var(--c);margin-right:4px}
.dashed{border-top-style:dashed}.sep{border-top:1px solid var(--line);padding-top:10px;margin-top:7px}
#attention{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px}#attention button{flex:1;min-width:106px}
#attention b{font-size:14px}
#summary{padding:8px 10px;background:#edf7f5;border-radius:7px;margin-top:8px;font-size:13px}
#summary b{color:#985024}.wrap{overflow:auto;border:1px solid var(--line);border-radius:8px;margin-top:9px}
table{width:100%;white-space:nowrap;border-collapse:separate;border-spacing:0;text-align:right;font:13px/1.3 var(--mono)}
th,td{padding:0 6px;height:29px;border-bottom:1px solid #e9eff2}th{background:#eff4f8;color:#395568;font:600 13px -apple-system,"PingFang SC",sans-serif}
td:first-child,th:first-child{text-align:center}tr:last-child td{border-bottom:0}
tbody tr:nth-child(even){background:#f9fbfc}tbody tr:hover,tbody tr:focus-within{background:#eaf5f4}
tbody tr{cursor:pointer}.bar{background:linear-gradient(90deg,var(--bar) var(--w),transparent var(--w))}
#compare th,#compare td{height:33px}.pick td{background:#e3f3ee;box-shadow:inset 0 1px var(--teal),inset 0 -1px var(--teal)}
#compare button{font:inherit;background:none;border:0;padding:3px 6px;color:var(--teal)}
footer{padding:0 4px}footer p+p{margin-top:4px}
@media(max-width:1190px){.split{grid-template-columns:1fr}.frame canvas{height:285px}#heads button{min-width:65px}}
@media(max-width:680px){.card{padding:10px}h2{font-size:16px}.compact button,#heads button{padding:4px 6px;font-size:12px}
#heads{display:grid;grid-template-columns:repeat(6,1fr);width:100%;gap:3px}#heads button{min-width:0;padding:5px 2px}#heads small{font-size:10px}
.legend{grid-template-columns:repeat(2,minmax(0,1fr))}.legend button{font-size:12px}.legend b{font-size:13px;display:inline;margin-left:4px}
.frame canvas{height:230px}.frame.short canvas{height:132px}td,th{font-size:12px;padding:0 4px}#slider{min-width:60px}
.flex,.between{gap:6px 8px}}
#layers{display:grid;grid-template-columns:repeat(20,minmax(0,1fr));gap:4px;flex:1}
#layers button{font:600 13px var(--mono);padding:7px 0}
#layers .global:not([aria-pressed=true]){color:#614494;background:#f1eefa;border-color:#d7cfec}
#heads button{min-width:54px;padding:5px 8px;font-size:13px}
#compareHeads[aria-pressed=true]{background:#ad510f;border-color:#ad510f}
#sample{font-size:13px;background:#edf4f8;border-radius:7px;padding:8px 10px;line-height:1.55}
#sample.low{background:#fff2df;color:#884017}
#coverage{display:block;background:#d6e2e9;height:4px;border-radius:2px;margin-top:6px;overflow:hidden}
#coverage i{display:block;background:var(--teal);height:100%}.low #coverage i{background:#d47821}
#sampleNote{color:var(--muted);font-size:13px;margin-top:5px}
#mid th,#mid td{padding:0 5px;height:30px}#mid td:first-child,#mid th:first-child{padding:0}
#mid button{width:100%;border:0;border-radius:0;font:inherit;padding:5px}
#mid td:nth-last-child(2){color:#704197}#mid td:last-child{color:var(--teal)}
#mid .selected td{box-shadow:inset 0 1px var(--teal),inset 0 -1px var(--teal)}
#peaks{font-weight:600;color:var(--teal)}.dim{color:#7a8d9d}
#siblings{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:8px;margin-top:10px}
#siblings button{text-align:left;padding:8px 10px;min-width:0}
#siblings button[aria-pressed=true]{background:#e9f6f2;color:var(--teal);box-shadow:inset 0 0 0 1px var(--teal)}
#siblings canvas{width:100%;height:74px;display:block;margin:3px 0}
#siblings small{display:block;font-size:12px}
@media(max-width:970px){#siblings{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media(max-width:580px){#siblings{grid-template-columns:repeat(2,minmax(0,1fr))}}
#scoreCaption{min-height:2.7em}#summary{line-height:1.7}
#heads button[aria-pressed=true]{font-weight:650}
@media(max-width:900px){#layers{grid-template-columns:repeat(10,minmax(0,1fr))}.layerSelect{display:block}.layerSelect b{display:inline-block;margin-bottom:5px}}
@media(max-width:680px){#heads button{min-width:0;padding:4px}.legend button{font-size:12px}.legend b{font-size:13px}#mid td,#mid th{padding:0 4px}}
</style>
</head>
<body><main>
<header class="between">
<div><strong>0.8B　/　Partial RoPE　/　20 层 Q00 ＋ 第 1 层同组查询头</strong>
<h1>旋转后 qᵀk 随相对距离的变化</h1>
<p class="muted">横轴 d = m − n。0 为当前位置，1 为前一位。纵轴是旋转后的 128 维实测内积，包含 NoPE，未除以 √128。</p></div>
<button id="export">导出当前头 CSV</button>
</header>
<nav class="card">
<div class="flex layerSelect"><b>各层 Q00</b><div id="layers"></div></div>
<div class="between note">
<div class="flex"><b>第 1 层 KV0</b><div id="heads" class="buttons"></div><button id="compareHeads">对比 Q00 和 Q01</button></div>
<span class="muted">紫色为全局层，其余为 SWA</span>
</div>
<div class="between sep">
<div class="flex"><b>距离范围</b><div class="buttons compact" id="ranges"></div></div>
<div id="range"><input type="number" id="lo" min="0" aria-label="起始距离">到<input type="number" id="hi" min="1" aria-label="结束距离"><button id="zoom">设定范围</button></div>
</div>
<div id="selector"><b>查看 d</b><input type="number" min="0" id="dist" aria-label="距离 d">
<input type="range" step="1" id="slider" aria-label="选中距离"><div class="buttons compact" id="jumps"></div></div>
</nav>
<div class="split">
<article class="card">
<div class="between"><h2 id="plotTitle"></h2><span id="peaks"></span></div>
<div class="legend" id="legend"></div>
<div class="frame"><canvas id="score" aria-label="实测内积与固定系数曲线"></canvas><canvas id="scoreCursor" class="cursor" aria-hidden="true"></canvas></div>
<p class="muted" id="scoreCaption"></p>
<div class="between sep"><h2>逐查询注意力</h2><div id="scales" class="buttons compact"></div></div>
<div class="legend" id="attention"></div>
<div class="frame short"><canvas id="weight" aria-label="平均注意力与成为第一名的概率"></canvas><canvas id="weightCursor" class="cursor" aria-hidden="true"></canvas></div>
<p class="muted" id="weightNote"></p>
</article>
<article class="card">
<div class="between"><h2 id="planeTitle"></h2><div id="view" class="buttons compact"></div></div>
<div id="sample" class="note"><span id="counts"></span><span id="coverage"><i id="fill"></i></span></div>
<p id="sampleNote"></p>
<div class="wrap"><table id="mid"><thead id="titles"></thead><tbody id="planes"></tbody></table></div>
<div class="between note"><div class="buttons compact" id="lineActions"></div><small>点击一行查看该项</small></div>
<div id="summary"></div>
<p class="muted note">振幅按当前头最大值画条。末两列均为当前距离的未缩放分量。固定值使用整批位置对的平均系数，实测值按当前距离取平均。</p>
</article></div>
<section class="card">
<div class="between"><h2>第 1 层 · 共享 KV0 的六个查询头</h2><span class="muted">同一纵轴，d = 0–512。橙点标出旋转后实测内积最高的位置。点击切换。</span></div>
<div id="siblings"></div>
</section>
<section class="card">
<div class="between"><h2 id="compareTitle"></h2><span class="muted">点击任意行定位。峰位在全部有效整数距离中确定。</span></div>
<div class="wrap"><table id="compare"><thead><tr><th>d</th><th>有效 n</th><th>覆盖率</th><th>旋转后</th><th>旋转前</th><th>实测 RoPE</th><th>实测 NoPE</th><th>固定 16 项</th><th>平均注意力</th><th>第一名比例</th></tr></thead><tbody id="checkpoints"></tbody></table></div>
</section>
<footer>
<p><strong>样本与分母</strong>　从验证集中选取同一文档内至少有 512 个历史位置的 262,289 个查询。SWA 层 d 为 0 至 512。全局层还包括更远的键，各距离内积仅在具有该键的 n(d) 个查询间平均。远处 n(d) 较小时，少数样本就能明显改变均值。</p>
<p><strong>内积与注意力</strong>　旋转前、后均为 QK 归一化后的 128 维内积。旋转后 = 32 维 RoPE + 96 维 NoPE。每个查询独立用自身全部可见键的内积除以 √128 并做 softmax，再统计平均权重和成为第一名的比例。两者的分母固定为 262,289，不可见位置计 0。改变横轴范围不会重新归一化。</p>
<p><strong>固定系数对照</strong>　以该头在整批因果可见位置对上测得的 Āᵢ 和 B̄ᵢ 合成 fᵢ(d) = Āᵢ cos(θᵢd) + B̄ᵢ sin(θᵢd)。Cᵢ = √(Āᵢ² + B̄ᵢ²)，aᵢ 为最小严格正峰位，ρᵢ = Cᵢ / E[C]。固定 16 项仅含旋转部分。频率表的样本包含短历史查询，和按距离统计的样本范围不同。</p>
</footer>
</main><script>
'use strict';
const {n:N,fields,data}=__PAYLOAD__;
const el=id=>document.getElementById(id),seq=n=>Array.from({length:n},(_,i)=>i), pad=x=>String(x).padStart(2,'0');
const idx=seq(16),fmt=(v,n=6)=>String(+v.toPrecision(n)), num=v=>v.toFixed(4), whole=v=>v.toLocaleString('en-US');
const percent=v=>v===0?'0%':v>=.001?(v*100).toFixed(2)+'%':fmt(100*v,3)+'%';
const btn=(k,v,text,on=false,css='')=>`<button class="${css}" data-${k}="${v}" aria-pressed="${on}">${text}</button>`;
const tag=(l,h=0)=>'L'+pad(l)+'Q'+pad(h);
const style={
  raw:['旋转后 128 维','#025e9f'],pre_raw:['旋转前 128 维','#aa5008',1],
  rope:['实测 RoPE','#007e6d'],nope:['实测 NoPE','#8b6b1f',1],
  fixed:['固定 16 项','#6752a4',1],one:['实测单项','#087749'],wave:['固定单项','#aa3e7e',1],
  peer:['对照头','#ce4717'],prob:['平均注意力','#09649b'],top:['第一名比例','#08755e',1],
  peerProb:['对照权重','#c65212'],peerTop:['对照第一','#84459a',1]
};
let current='L01Q01',d=0,lo=0,hi=512,i=7,head,lines,limit,spans;
let view='phase',scale='linear',geos={},scoreKeys=[],weightKeys=[];
const visible=new Set(['raw','prob','top']);
function decode(key){
  const r=data[key];
  if(!r.cols){
    const s=atob(r.blob),buffer=new ArrayBuffer(s.length),bytes=new Uint8Array(buffer);
    for(let j=0;j<s.length;j++)bytes[j]=s.charCodeAt(j);
    const floats=new Float64Array(buffer);
    if(new Uint8Array(new Uint16Array([1]).buffer)[0]===0){
      const dv=new DataView(buffer);
      for(let j=0;j<floats.length;j++)floats[j]=dv.getFloat64(j*8,true);
    }
    r.cols=Object.fromEntries(fields.map((name,j)=>[name,floats.subarray(j*r.size,(j+1)*r.size)]));
    r.blob=null;
  }
  return r;
}
function argmax(a,l=0,r=a.length-1){let best=l;for(let j=l+1;j<=r;j++)if(a[j]>a[best])best=j;return best}
function wave(r,j){
  const [t,,,,A,B]=r.f[j],v=new Float64Array(r.size);
  for(let x=0;x<v.length;x++)v[x]=A*Math.cos(t*x)+B*Math.sin(t*x);
  return v;
}
function rebuild(){
  const total=new Float64Array(head.size);
  for(const j of idx){
    const a=wave(head,j);
    for(let x=0;x<a.length;x++)total[x]+=a[x];
  }
  lines={...head.cols,fixed:total,one:head.cols['rot_'+i],wave:wave(head,i)};
  scoreKeys=['raw','pre_raw','rope','nope','fixed','one','wave'];
  weightKeys=['prob','top'];
  if(head.layer===1){
    const q=head.q===0?1:0,other=decode(tag(1,q)).cols;
    lines.peer=other.raw;lines.peerProb=other.prob;lines.peerTop=other.top;
    style.peer[0]='对照 Q'+pad(q)+' 旋转后';
    style.peerProb[0]='Q'+pad(q)+' 权重';style.peerTop[0]='Q'+pad(q)+' 第一';
    scoreKeys.push('peer');weightKeys.push('peerProb','peerTop');
  }
  if(!scoreKeys.some(k=>visible.has(k)))visible.add('raw');
  if(!weightKeys.some(k=>visible.has(k)))visible.add('prob');
  style.one[0]='实测 i = '+i;style.wave[0]='固定 i = '+i;
}
function choose(key){
  const prev=limit;head=decode(key);current=key;limit=head.size-1;
  if(prev!==limit){lo=0;hi=limit}
  if(d<lo||d>hi)d=lo;
  i=argmax(head.f.map(f=>f[1]));
  if(head.layer!==1)removePeer();
  rebuild();refresh();
}
function removePeer(){for(const k of ['peer','peerProb','peerTop'])visible.delete(k)}
function comparison(){
  const off=head.layer===1&&head.q<2&&visible.has('peer')&&visible.has('raw');
  visible.clear();visible.add('raw');visible.add('prob');visible.add('top');
  if(!off){visible.add('peer');visible.add('peerProb')}
  choose(head.layer===1&&head.q===0?'L01Q00':'L01Q01');
}
function controls(){
  const global=head.layer%4===0;
  el('layers').innerHTML=seq(20).map(j=>btn('head',tag(j+1),pad(j+1),tag(j+1)===current,(j+1)%4===0?'global':'')).join('');
  el('heads').innerHTML=seq(6).map(j=>btn('head',tag(1,j),'Q'+pad(j),current===tag(1,j))).join('');
  el('compareHeads').setAttribute('aria-pressed',head.layer===1&&head.q<2&&visible.has('raw')&&visible.has('peer'));
  spans=[[0,15],[0,64],[1,64],[0,256],[0,512]];
  if(global&&limit>512)spans.push([513,limit],[Math.max(0,limit-511),limit],[0,limit]);
  el('ranges').innerHTML=spans.map(([l,r],j)=>btn('span',j,l+'–'+r,lo===l&&hi===r)).join('');
  el('lo').max=limit-1;el('hi').max=limit;el('lo').value=lo;el('hi').value=hi;
  el('slider').min=lo;el('slider').max=hi;el('dist').max=limit;
  const jumps=[...new Set([0,1,16,22,34,203,512,limit])];
  el('jumps').innerHTML=jumps.map(x=>btn('jump',x,x,x===d)).join('');
  el('scales').innerHTML=btn('scale','linear','线性',scale==='linear')+btn('scale','sqrt','平方根轴',scale==='sqrt');
  el('view').innerHTML=btn('view','phase','振幅与相位',view==='phase')+btn('view','coef','平均系数',view==='coef');
  el('lineActions').innerHTML=btn('show','solo','只看第 '+i+' 项')+btn('show','all','恢复实测总分');
  el('plotTitle').textContent=`${current} · ${global?'全局':'SWA'} · 逐距离平均内积`;
  const peak=argmax(lines.raw);
  el('peaks').textContent=`全程内积峰 d = ${peak}（n = ${whole(lines.n[peak])}）`;
  el('compareTitle').textContent=`${current} 的关键距离`;
  el('sampleNote').textContent=global?'有效样本数随距离变化。浅橙区域表示能看到该键的查询少于 10%。':'完整窗口的每个距离均有 262,289 个查询。';
  el('scoreCaption').textContent=`当前 d = ${lo}–${hi}，区间内实测旋转后内积在 d = ${argmax(lines.raw,lo,hi)} 最高。只看历史位置 d = 1–512 时，最高点为 ${argmax(lines.raw,1,512)}。点选数值框切换曲线，移动指针查看读数。`;
  el('weightNote').textContent=`平均注意力最高在 d = ${argmax(lines.prob)}，第一名比例最高在 d = ${argmax(lines.top)}。分母均为 262,289，不可见的键计 0。`;
}
function legend(id,keys){
  el(id).innerHTML=keys.map(k=>{
    const [label,color,dash]=style[k];
    return `<button data-line="${k}" aria-pressed="${visible.has(k)}" style="--c:${color};--wash:${color}0c"><span class="dot ${dash?'dashed':''}"></span>${label}<b id="v${k}"></b></button>`;
  }).join('');
}
function frequencyTable(){
  const phase=view==='phase',max=Math.max(...head.f.map(f=>f[1]));
  const fields=phase?['i','θᵢ','Cᵢ','aᵢ','ρᵢ','固定','实测']:['i','周期','Āᵢ','B̄ᵢ','E[C]','固定','实测'];
  el('titles').innerHTML='<tr>'+fields.map(s=>'<th>'+s+'</th>').join('')+'</tr>';
  el('planes').innerHTML=head.f.map(([t,c,a,rho,A,B,m],j)=>{
    const vals=phase?[t,c,a,rho]:[2*Math.PI/t,A,B,m];
    const cells=vals.map((v,k)=>{
      const bar=phase&&k===1?` class="bar" style="--w:${100*v/max}%;--bar:${c===max?'#8ad8c7':'#d9e9f4'}"`:'';
      return `<td${bar} title="${v}">${fmt(v,k===3?4:5)}</td>`;
    }).join('');
    return `<tr data-freq="${j}" class="${j===i?'selected':''}"><td>${btn('freq',j,j,j===i)}</td>${cells}<td id="f${j}"></td><td id="r${j}"></td></tr>`;
  }).join('');
  const [t,c,a,rho]=head.f[i],period=2*Math.PI/t;
  el('summary').innerHTML=`<strong>i = ${i}</strong>　维度 (${i}, ${i+16})　·　周期 ${fmt(period,7)} token<br>Cᵢ = ${fmt(c,7)}，aᵢ = ${fmt(a,7)}，ρᵢ = ${fmt(rho)}。上一周期峰位为 ${fmt(a-period)}。`;
}
function checkpoints(){
  const a=[0,1,2,lo,hi,d,512,limit,argmax(lines.raw),argmax(lines.raw,1,512),argmax(lines.raw,lo,hi),argmax(lines.fixed),argmax(lines.prob),argmax(lines.top),argmax(lines.top,1,512)];
  const list=[...new Set(a)].sort((a,b)=>a-b);
  el('checkpoints').innerHTML=list.map(x=>{
    const cells=['raw','pre_raw','rope','nope','fixed'].map(k=>`<td title="${lines[k][x]}">${num(lines[k][x])}</td>`).join('');
    return `<tr data-go="${x}" class="${x===d?'pick':''}"><td>${btn('go',x,x)}</td><td>${whole(lines.n[x])}</td><td>${percent(lines.n[x]/N)}</td>${cells}<td>${percent(lines.prob[x])}</td><td>${percent(lines.top[x])}</td></tr>`;
  }).join('');
}
function canvas(id){
  const node=el(id),ratio=window.devicePixelRatio||1,w=node.clientWidth,h=node.clientHeight;
  if(!w||!h)return null;
  const width=Math.round(w*ratio),height=Math.round(h*ratio);
  if(node.width!==width||node.height!==height){node.width=width;node.height=height}
  const ctx=node.getContext('2d');
  ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,w,h);
  return {ctx,w,h};
}
function line(ctx,x1,y1,x2,y2,color){
  ctx.strokeStyle=color;ctx.lineWidth=1;
  ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke();
}
function mark(ctx,x,y,color,r=3){
  ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();
  ctx.strokeStyle='#fff';ctx.lineWidth=1;ctx.stroke();
}
function groupOverview(){
  const six=seq(6).map(q=>decode(tag(1,q)).cols);
  const floor=Math.min(...six.map(row=>Math.min(...row.raw))),ceil=Math.max(...six.map(row=>Math.max(...row.raw)));
  el('siblings').innerHTML=six.map(({raw,prob},q)=>{
    const label=tag(1,q);
    return btn('sibling',label,`<b>Q${pad(q)}</b>　峰位 ${argmax(raw)}<canvas id="mini${q}" aria-hidden="true"></canvas><small>平均注意力峰位 ${argmax(prob)}</small>`,label===current);
  }).join('');
  six.forEach(({raw},q)=>{
    const box=canvas('mini'+q);if(!box)return;
    const {ctx,w,h}=box,X=x=>4+x*(w-8)/512,Y=y=>4+(ceil-y)*(h-8)/(ceil-floor||1);
    if(floor<0&&ceil>0)line(ctx,0,Y(0),w,Y(0),'#bacbd6');
    ctx.beginPath();ctx.strokeStyle=current===tag(1,q)?'#00695d':'#40779b';ctx.lineWidth=1.4;
    ctx.moveTo(X(0),Y(raw[0]));for(let x=1;x<=512;x++)ctx.lineTo(X(x),Y(raw[x]));ctx.stroke();
    const j=argmax(raw);mark(ctx,X(j),Y(raw[j]),'#c25518',3.6);
  });
}
function nice(x){
  const order=10**Math.floor(Math.log10(x));
  return ([1,2,2.5,5,10].find(k=>k*order>=x)??10)*order;
}
function graph(id){
  const box=canvas(id);if(!box)return;
  const {ctx,w,h}=box,prob=id==='weight',left=60,right=w-25,top=13,bottom=h-32;
  const X=x=>left+(x-lo)/(hi-lo)*(right-left);
  const sqrt=prob&&scale==='sqrt';
  const tr=prob?(sqrt?v=>Math.sqrt(v):v=>v):v=>v;
  const entries=[],keys=prob?weightKeys:scoreKeys;
  for(const k of [...keys].reverse())if(visible.has(k)){
    const dense=hi-lo>200;
    entries.push({a:lines[k],color:style[k][1],dash:style[k][2],width:hi-lo>1800?.9:k==='raw'?(dense?1.55:2.7):(dense?1.15:2)});
  }
  let ymin=prob?0:Infinity,ymax=prob?0:-Infinity;
  for(const {a} of entries)for(let x=lo;x<=hi;x++){const y=tr(a[x]);ymin=Math.min(ymin,y);ymax=Math.max(ymax,y)}
  if(ymax-ymin<=Math.max(1e-24,Math.abs(ymax)*1e-12)){if(!prob)ymin-=1;ymax+=1}
  const gap=(ymax-ymin)*.075;ymax+=gap;if(!prob)ymin-=gap;
  const Y=v=>bottom-(tr(v)-ymin)/(ymax-ymin)*(bottom-top);
  geos[id]={X,Y,entries,left,right,top,bottom};
  if(lines.n[hi]<N/10){
    let x=lo;while(lines.n[x]>=N/10)x++;
    const p=Math.max(left,X(x-.5));
    ctx.fillStyle='#fff1de';ctx.fillRect(p,top,right-p,bottom-top);
  }
  ctx.font='12px Menlo,Consolas,monospace';ctx.textBaseline='middle';ctx.fillStyle='#465e72';ctx.textAlign='right';
  const step=nice((ymax-ymin)/(prob?3.6:5));
  for(let j=Math.ceil(ymin/step);j<=Math.floor(ymax/step);j++){
    const val=sqrt?(j*step)**2:j*step,y=Y(val);
    line(ctx,left,y,right,y,j?'#e3eaf0':'#98adb8');
    const label=prob?fmt(val*100,3)+'%':fmt(val,4);
    ctx.fillText(label,left-6,y,left-8);
  }
  const freq=hi-lo<=18&&w>500?1:Math.ceil(nice((hi-lo)/Math.max(4,Math.floor((right-left)/53))));
  const ticks=[lo];for(let x=lo+freq;x<=hi-freq*.72;x+=freq)ticks.push(x);ticks.push(hi);
  line(ctx,left,bottom,right,bottom,'#b7c8d2');ctx.textAlign='center';
  for(const x of ticks){line(ctx,X(x),bottom,X(x),bottom+4,'#aabcc7');ctx.fillText(x,X(x),bottom+16)}
  for(const {a,color,dash,width} of entries){
    ctx.beginPath();ctx.lineWidth=width;ctx.lineJoin='round';ctx.strokeStyle=color;
    ctx.setLineDash(dash?[5,3]:[]);
    ctx.moveTo(X(lo),Y(a[lo]));for(let x=lo+1;x<=hi;x++)ctx.lineTo(X(x),Y(a[x]));ctx.stroke();
    ctx.setLineDash([]);ctx.globalAlpha=1;
    if(hi-lo<=25)for(let x=lo;x<=hi;x++)mark(ctx,X(x),Y(a[x]),color,3);
  }
}
function cursor(id){
  const box=canvas(id+'Cursor'),geometry=geos[id];if(!box||!geometry)return;
  const {ctx,w}=box,{X,Y,top,bottom,entries}=geometry,x=X(d);
  ctx.setLineDash([3,3]);line(ctx,x,top,x,bottom,'#52697b');ctx.setLineDash([]);
  for(const {a,color} of entries)mark(ctx,x,Y(a[d]),color,4.3);
  const text='d = '+d;
  ctx.font='12px Menlo,Consolas,monospace';ctx.textAlign='center';ctx.textBaseline='middle';
  const bw=ctx.measureText(text).width+12,lx=Math.max(0,Math.min(w-bw,x-bw/2));
  ctx.fillStyle='#173448';ctx.fillRect(lx,bottom+4,bw,22);ctx.fillStyle='#fff';ctx.fillText(text,lx+bw/2,bottom+15);
}
function put(id,v,display){const node=el(id);node.textContent=display;node.title=v}
function inspect(){
  el('dist').value=d;el('slider').value=d;
  el('planeTitle').textContent=`逐项分解 · d = ${d}`;
  const coverage=lines.n[d]/N;
  el('counts').innerHTML=`<b>有效 n = ${whole(lines.n[d])}</b> / ${whole(N)}　·　覆盖率 ${percent(coverage)}${coverage<.1?'　·　远端样本较少':''}`;
  el('fill').style.width=100*coverage+'%';el('sample').className=coverage<.1?'note low':'note';
  for(const node of el('jumps').children)node.setAttribute('aria-pressed',d===+node.dataset.jump);
  for(const k of scoreKeys)put('v'+k,lines[k][d],num(lines[k][d]));
  for(const k of weightKeys)put('v'+k,lines[k][d],percent(lines[k][d]));
  for(const j of idx){
    const [t,,,,A,B]=head.f[j],v=A*Math.cos(t*d)+B*Math.sin(t*d),r=lines['rot_'+j][d];
    put('f'+j,v,num(v));put('r'+j,r,num(r));
  }
  checkpoints();cursor('score');cursor('weight');
}
function render(){graph('score');graph('weight');inspect();groupOverview()}
function refresh(){
  controls();frequencyTable();legend('legend',scoreKeys);legend('attention',weightKeys);render();
}
function pick(x){
  if(!Number.isFinite(x))return;
  d=Math.min(limit,Math.max(0,Math.round(x)));
  if(d<lo||d>hi){
    if(d<=512){lo=0;hi=512}
    else{lo=0;hi=limit}
    refresh();
  }else inspect();
}
function zoom(l,r){
  if(Number.isInteger(l)&&Number.isInteger(r)&&0<=l&&l<r&&r<=limit){
    lo=l;hi=r;if(d<lo||d>hi)d=lo;
  }
  refresh();
}
function pointer(id,e){
  const geo=geos[id];if(!geo)return;
  const x=e.clientX-el(id).getBoundingClientRect().left;
  const next=Math.round(lo+Math.max(0,Math.min(1,(x-geo.left)/(geo.right-geo.left)))*(hi-lo));
  if(next!==d)pick(next);
}
for(const id of ['score','weight'])for(const type of ['pointerdown','pointermove'])el(id).addEventListener(type,e=>pointer(id,e));
el('slider').oninput=e=>pick(+e.target.value);
el('dist').onchange=e=>pick(+e.target.value);
el('dist').onkeydown=e=>{if(e.key==='Enter')pick(+e.target.value)};
el('zoom').onclick=()=>zoom(+el('lo').value,+el('hi').value);
for(const key of ['lo','hi'])el(key).onkeydown=e=>{if(e.key==='Enter')el('zoom').onclick()};
el('compareHeads').onclick=comparison;
document.addEventListener('click',e=>{
  const node=e.target.closest('button,tr[data-freq],tr[data-go]');if(!node)return;
  const k=Object.keys(node.dataset)[0];if(!k)return;
  const v=node.dataset[k];
  switch(k){
    case 'head':choose(v);break;
    case 'sibling':
      lo=0;hi=512;visible.clear();visible.add('raw');visible.add('prob');visible.add('top');
      choose(v);pick(argmax(lines.raw));break;
    case 'span':zoom(...spans[+v]);break;
    case 'jump':case 'go':pick(+v);break;
    case 'freq':i=+v;lines.one=lines['rot_'+i];lines.wave=wave(head,i);
      style.one[0]='实测 i = '+i;style.wave[0]='固定 i = '+i;
      visible.add('one');visible.add('wave');refresh();break;
    case 'show':
      for(const key of scoreKeys)visible.delete(key);
      if(v==='solo'){visible.add('one');visible.add('wave')}else visible.add('raw');
      refresh();break;
    case 'scale':scale=v;refresh();break;
    case 'view':view=v;refresh();break;
    case 'line':{
      const keys=scoreKeys.includes(v)?scoreKeys:weightKeys;
      if(!visible.has(v))visible.add(v);
      else if(keys.some(key=>key!==v&&visible.has(key)))visible.delete(v);
      refresh();break;
    }
  }
  if(node.tagName==='BUTTON')document.querySelector(`button[data-${k}="${v}"]`)?.focus({preventScroll:true});
});
el('export').onclick=()=>{
  const rows=[['label','layer','head','d',...fields,'fixed',...idx.map(j=>'fixed_'+j)].join(',')];
  const fx=idx.map(j=>wave(head,j));
  for(let x=0;x<=limit;x++){
    rows.push([current,head.layer,head.q,x,...fields.map(k=>lines[k][x]),lines.fixed[x],...fx.map(a=>a[x])].join(','));
  }
  const url=URL.createObjectURL(new Blob([rows.join('\n')+'\n'],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');a.href=url;a.download=current+'_unscaled_qk.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
function init(){
  const p=new URLSearchParams(location.hash.slice(1));
  const key=p.get('label');
  visible.clear();visible.add('raw');visible.add('prob');visible.add('top');
  limit=undefined;d=0;
  choose(key&&Object.hasOwn(data,key)?key:'L01Q01');
  if(p.get('compare')==='1'&&head.layer===1)comparison();
  if(p.has('lo')&&p.has('hi'))zoom(+p.get('lo'),+p.get('hi'));
  if(p.has('d'))pick(+p.get('d'));
}
window.addEventListener('resize',render);window.addEventListener('hashchange',init);
init();
</script></body></html>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root
    data = pack(root)
    page = HTML.replace("__PAYLOAD__", json.dumps(data, allow_nan=False, separators=(",", ":")))
    out = root / "index.html"
    out.write_text(page, encoding="utf-8")
    print(f"Built {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
