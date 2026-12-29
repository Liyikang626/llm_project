"""Generate an offline KV3 viewer. Input files are data/rope.csv and distance.csv."""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HEADS = tuple(f"L02Q{q}" for q in range(18, 24))
DIST = ("raw", "pre_raw", "actual", "rope", "nope", "fixed", "prob", "top1")
PLANES = ("theta", "C", "a", "rho", "A", "B")
OPTIONAL = tuple(f"{k}_drop{i}" for i in range(16) for k in ("prob", "top1"))
N = 262289


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        yield from csv.DictReader(src)


def prepare(root):
    """Validate both decompositions before serializing unrounded numeric values."""
    f = {name: [None] * 16 for name in HEADS}
    for r in read_rows(root / "data/rope.csv"):
        name = f"L{int(r['layer']):02d}Q{int(r['head']):02d}"
        if name not in f:
            continue
        i = int(r["i"])
        if not (0 <= i < 16 and f[name][i] is None and int(r["kv_head"]) == 3):
            raise ValueError(f"Unexpected RoPE row for {name}, i={i}")
        t, c, a, rho, A, B = args = [float(r[k]) for k in PLANES]
        if not (0 < a <= math.tau / t and math.isclose(t, 100000 ** (-i / 16))
                and math.isclose(A, c * math.cos(t*a), abs_tol=1e-10)
                and math.isclose(B, c * math.sin(t*a), abs_tol=1e-10)
                and math.isclose(c, rho * float(r["mean_C"]))):
            raise ValueError(f"Inconsistent RoPE coefficients for {name}, i={i}")
        f[name][i] = args
    rows = {name: {} for name in HEADS}
    for r in read_rows(root / "distance.csv"):
        name, d = r["label"], int(r["d"])
        if name not in rows or d in rows[name] or not 0 <= d <= 512:
            raise ValueError(f"Unexpected or duplicate record at {name}, d={d}")
        if "queries" in r and int(r["queries"]) != N:
            raise ValueError(f"Unexpected number of full windows at {name}, d={d}")
        rows[name][d] = r
    result = {}
    for name in HEADS:
        if None in f[name] or len(rows[name]) != 513:
            raise ValueError(f"Incomplete data for {name}")
        extra = [k for k in OPTIONAL if all(r.get(k) for r in rows[name].values())]
        data = {k: [float(rows[name][d][k]) for d in range(513)] for k in (*DIST, *extra)}
        rot = [[float(rows[name][d][f"rot_{j}"]) for d in range(513)] for j in range(16)]
        for d in range(513):
            empirical = math.fsum(series[d] for series in rot)
            fixed = math.fsum(A*math.cos(t*d) + B*math.sin(t*d)
                              for t, _, _, _, A, B in f[name]) / math.sqrt(128)
            for k, x in [("raw", (empirical + data["nope"][d])*math.sqrt(128)),
                         ("actual", empirical + data["nope"][d]), ("rope", empirical), ("fixed", fixed)]:
                if not math.isclose(x, data[k][d], abs_tol=2e-6, rel_tol=1e-6):
                    raise ValueError(f"{name} d={d} {k}: {x} != {data[k][d]}")
        for k in ("prob", "top1", *extra):
            values = data[k]
            if min(values) < 0 or max(values) > 1 or not math.isclose(math.fsum(values), 1., abs_tol=1e-5):
                raise ValueError(f"Invalid probability mass at {name}, {k}")
        result[name[-2:]] = dict(f=f[name], rot=rot, **data)
    return result


HTML = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第 2 层 KV3 · 旋转后 qᵀk 与相对距离</title>
<style>
:root{--ink:#152c43;--muted:#50677a;--line:#dce5ea;--teal:#006c60;--tint:#e2f4ef;--mono:Menlo,Consolas,monospace}
*{box-sizing:border-box}body{margin:0;background:#f3f7fa;color:var(--ink);font:14px/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1630px;margin:auto;padding:0 clamp(10px,2.6vw,42px) 32px}header{padding:16px 0 13px;border-top:4px solid var(--teal)}
h1,h2,h3,p{margin:0}h1{font-size:clamp(21px,2vw,29px);letter-spacing:-.025em}h2{font-size:18px}h3{font-size:15px}
small,.muted,footer{font-size:13px;color:var(--muted)}strong{color:var(--teal)}.mono{font-family:var(--mono)}
.flex,.between,.buttons{display:flex;flex-wrap:wrap;align-items:center;gap:6px 11px}.between{justify-content:space-between}.buttons{gap:4px}
.card{background:#fff;border:1px solid var(--line);border-radius:11px;padding:13px 16px;min-width:0;margin-bottom:12px}
.split{display:grid;grid-template-columns:minmax(0,1.33fr) minmax(510px,1fr);gap:12px;align-items:start}
button,input,select{font:inherit;color:inherit}button,input[type=number],select{border:1px solid #c7d6df;border-radius:6px;background:#fff;padding:4px 8px}
button,select,input[type=range],input[type=checkbox],label{cursor:pointer}button:hover,select:hover{border-color:var(--teal)}
button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #3988c6;outline-offset:1px}
button[aria-pressed=true]{background:var(--teal);color:white;border-color:var(--teal)}
input[type=checkbox],input[type=range]{accent-color:var(--teal)}input[type=number]{width:66px;font:14px var(--mono)}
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
.mid td:first-child{padding:0 3px;width:54px}.mid td:first-child label{display:flex;align-items:center;justify-content:space-between;gap:4px;height:100%;padding-right:2px}
.mid td button{background:none;border:0;border-radius:0;font:inherit;color:var(--teal);padding:3px;width:26px}
.mid td button:hover{text-decoration:underline}.mid td:nth-last-child(2){color:#644690}.mid td:last-child{color:#006a67}
.mid tr[data-on="0"] td:not(:nth-last-child(-n+2)){color:#80909e}
#planeLegend{font-size:13px;padding:8px 0 0}
#compare th,#compare td{height:33px}.pick td{background:#e3f3ee;box-shadow:inset 0 1px var(--teal),inset 0 -1px var(--teal)}
#compare button{font:inherit;background:none;border:0;padding:3px 6px;color:var(--teal)}
footer{padding:0 4px}footer p+p{margin-top:4px}
@media(max-width:1190px){.split{grid-template-columns:1fr}.frame canvas{height:285px}#heads button{min-width:65px}}
@media(max-width:680px){.card{padding:10px}h2{font-size:16px}.compact button,#heads button{padding:4px 6px;font-size:12px}
#heads{display:grid;grid-template-columns:repeat(6,1fr);width:100%;gap:3px}#heads button{min-width:0;padding:5px 2px}#heads small{font-size:10px}
.legend{grid-template-columns:repeat(2,minmax(0,1fr))}.legend button{font-size:12px}.legend b{font-size:13px;display:inline;margin-left:4px}
.frame canvas{height:230px}.frame.short canvas{height:132px}td,th{font-size:12px;padding:0 4px}#slider{min-width:60px}
.flex,.between{gap:6px 8px}}
</style>
</head>
<body><main>
<header class="between">
<div><strong>0.8B　/　Partial RoPE　/　第 2 层 · KV3</strong>
<h1>旋转后 qᵀk 随相对距离 m − n 的变化</h1>
<p class="muted">横轴 d = m − n。0 是当前位置，1 是前一位。头号下方为 d = 1 的实测平均注意力。</p></div>
<div id="heads" class="buttons"></div>
</header>
<nav class="card">
<div class="between">
<div class="flex"><b>距离范围</b><div id="ranges" class="buttons compact"></div></div>
<div id="range"><input id="lo" type="number" min="0" max="511" aria-label="起始距离">至<input id="hi" type="number" min="1" max="512" aria-label="结束距离"><button id="zoom">更新范围</button></div>
</div>
<div id="selector">
<label for="dist"><b>查看 d</b></label><input id="dist" type="number" min="0" max="512" value="1">
<input id="slider" type="range" min="0" max="512" step="1" value="1" aria-label="选中距离">
<div class="buttons compact" id="jumps"></div>
<button id="export" title="导出本头在全部 513 个距离上的数据">导出 CSV</button>
</div>
</nav>
<div class="split">
<article class="card">
<div class="between"><h2 id="plotTitle"></h2><div id="units" class="buttons compact"></div></div>
<p class="muted note" id="unitNote"></p>
<div class="legend" id="legend"></div>
<div class="frame"><canvas id="score" aria-label="逐距离实测平均分数和固定系数合成曲线"></canvas><canvas class="cursor" id="scoreCursor" aria-hidden="true"></canvas></div>
<p class="muted" id="scoreCaption"></p>
<div class="between sep"><h2>逐查询注意力</h2>
<div class="buttons compact" id="scales"></div>
</div>
<div class="legend" id="attention"></div>
<div class="frame short"><canvas id="weight" aria-label="逐查询 softmax 后的平均概率与最高分比例"></canvas><canvas class="cursor" id="weightCursor" aria-hidden="true"></canvas></div>
<p class="muted" id="weightNote"></p>
</article>
<article class="card">
<div class="between"><h2 id="planeTitle"></h2><span id="selected" class="muted"></span></div>
<div id="sets" class="buttons compact note"></div>
<div class="between note">
<label><input id="keep" type="checkbox" checked>组合分数保留 NoPE</label>
<label>只去掉 <select id="drop" aria-label="选择单个要删的频率"></select></label></div>
<div class="between note"><div id="view" class="buttons compact"></div>
<select id="individual" aria-label="显示各单项曲线"><option value="none">不另画单项</option><option value="rot">叠画勾选项 · 实测</option><option value="theory">叠画勾选项 · 固定</option></select></div>
<div class="wrap"><table class="mid"><thead id="titles"></thead><tbody id="planes"></tbody></table></div>
<p id="planeLegend" class="muted">勾选多项求和，点数字 i 可只看这一项。振幅 Cᵢ 始终未缩放，条长按本头最大值归一。末两列与主图使用同一单位。</p>
<div id="summary"></div>
</article></div>
<section class="card">
<div class="between"><h2 id="compareTitle"></h2><span class="muted">点选任意行定位距离。末两列为原模型逐查询结果。</span></div>
<div class="wrap"><table id="compare"><thead><tr><th>d</th><th>旋转后</th><th>旋转前</th><th>固定 16 项</th><th>实测 NoPE</th><th>固定勾选项</th><th>实测勾选项</th><th>组合分数</th><th>平均注意力</th><th>首位比例</th></tr></thead><tbody id="checkpoints"></tbody></table></div>
</section>
<footer>
<p><strong>旋转后与旋转前</strong>　默认纵轴为旋转后 128 维点积的逐距离实测均值，包含 96 维 NoPE。旋转前指同一批 Q、K 在本层 RoPE 前的 128 维点积。两者都在 QK 归一化之后。切换成 logit 时，主图、逐项贡献和分差统一除以 √128。</p>
<p><strong>固定系数</strong>　对同一头全部 195,817,384 个因果可见位置对先求 Āᵢ、B̄ᵢ。固定项 fᵢ(d) = Āᵢ cos(θᵢd) + B̄ᵢ sin(θᵢd)。Cᵢ = √(Āᵢ² + B̄ᵢ²)，aᵢ 是最小严格正峰位，ρᵢ 是 Cᵢ 与逐对振幅均值之比。该曲线只保留显式旋转带来的位置变化。</p>
<p><strong>逐距离实测</strong>　只取同一文档内具有完整 512 个历史位置的 262,289 个查询。每个 d 使用对应的真实 Q、K，逐对算出各旋转分量再取平均。实测总分 = 实测 RoPE + 实测 NoPE。组合分数只保留勾选的旋转分量，可以单独指定是否保留 96 维未旋转项。</p>
<p><strong>注意力</strong>　先对每个查询的全部 513 个键做 softmax，再按 d 平均概率。首位比例指该距离的键分数最高的查询占比。改变显示范围不会重新归一化。428 是此前移除 Q21 的 i = 7 后观察到的竞争位置，属于事后选点。</p>
</footer>
</main><script>
'use strict';
const data=__PAYLOAD__;
const el=id=>document.getElementById(id), seq=n=>Array.from({length:n},(_,i)=>i);
const indices=seq(16),distances=seq(513),heads=Object.keys(data);
const compact=(x,n=5)=>String(+x.toPrecision(n)), logit=x=>x.toFixed(4);
const percent=x=>x===0?'0%':x>=.001?(x*100).toFixed(2)+'%':compact(x*100,3)+'%';
const button=(key,v,label,on=false)=>`<button data-${key}="${v}" aria-pressed="${on}">${label}</button>`;
const palette=['#0876a8','#9b4f13','#674699','#c44d50','#35804d','#925c14','#3c6899','#00766f','#ad3e73','#8243a2','#587219','#355d7a','#77543a','#3e6475','#426b2b','#77577c'];
const spans=[[0,15],[0,64],[416,440],[0,512]],anchors=[0,1,2,7,428,512];
const scoreKeys=['actual','pre','fixed','nope','rope','synth','emp','combo'];
const styles={
  actual:['实测旋转后','#005997'],pre:['实测旋转前','#ad510f',1],fixed:['固定 16 项','#6652a7',1],
  rope:['实测 RoPE','#007e6d'],nope:['实测 NoPE','#846023',1],
  synth:['固定勾选项','#af437e',1],emp:['实测勾选项','#21763f'],combo:['组合分数','#d34b14'],
  prob:['原模型平均权重','#09699c'],top1:['原模型首位比例','#00856d',1],
  dp:['删项平均权重','#ce4b13'],dt:['删项首位比例','#8b479d',1]
};
let h='21',d=1,lo=0,hi=512,selected=indices.map(()=>true),keep=true,view='phase',scale='linear';
let raw=true,rx,fx,bright=new Set(['actual']),weights=new Set(['prob','top1','dp','dt']);
let head,lines,pKeys,drop,removed,subset,geometries={};
const fixed={};
for(const q of heads){
  fixed[q]=data[q].f.map(([t,c,a,rho,A,B])=>distances.map(x=>(A*Math.cos(t*x)+B*Math.sin(t*x))/Math.sqrt(128)));
}
function argmax(a){return a.indexOf(Math.max(...a))}
function windowFor(x){return x<=15?[0,15]:x<=64?[0,64]:x>=416&&x<=440?[416,440]:[0,512]}
function rebuild(){
  head=data[h];subset=indices.filter(i=>selected[i]);removed=indices.filter(i=>!selected[i]);
  drop=keep&&removed.length===1?removed[0]:null;
  const sum=arr=>distances.map(x=>subset.reduce((s,i)=>s+arr[i][x],0));
  const z=Math.sqrt(128),inUnits=a=>raw?a.map(v=>v*z):a;
  rx=head.rot.map(inUnits);fx=fixed[h].map(inUnits);
  const synth=sum(fx),emp=sum(rx),nope=inUnits(head.nope),combo=emp.map((v,x)=>v+(keep?nope[x]:0));
  lines={...head,synth,emp,nope,combo,rope:inUnits(head.rope),fixed:inUnits(head.fixed),
         actual:raw?head.raw:head.actual,pre:raw?head.pre_raw:head.pre_raw.map(v=>v/z)};
  pKeys=['prob','top1'];
  if(drop!==null){
    for(const [id,k] of [['dp','prob'],['dt','top1']]){
      const a=head[k+'_drop'+drop];if(a){lines[id]=a;pKeys.push(id)}
    }
  }
  if(!pKeys.some(k=>weights.has(k)))weights.add('prob');
}
function preset(k){
  const minus=k.startsWith('drop'),only=k.startsWith('only');
  selected=indices.map(i=>minus?i!==+k.slice(4):only?i===+k.slice(4):k==='all');
  keep=!(only||k==='clear');el('individual').value='none';
  if(minus){
    bright=new Set(['actual','combo']);weights=new Set(['prob','dp','dt']);
    if(k==='drop7'){lo=0;hi=512;d=428}else{d=1;lo=0;hi=k==='drop0'?15:512}
  }else if(only){
    bright=new Set(['synth','emp']);
    if(k==='only0'){lo=0;hi=15;d=1}
    if(k==='only7'){lo=0;hi=512;d=428}
  }else{
    bright=new Set(k==='all'?['actual','fixed','nope']:['actual','combo']);
    weights=new Set(['prob','top1']);
  }
  redraw();
}
function toggled(){
  bright=new Set(keep?['actual','combo']:['synth','emp']);
  weights=new Set(['prob','dp','dt']);
  redraw();
}
function controls(){
  el('heads').innerHTML=heads.map(q=>button('head',q,`Q${q}<small>${percent(data[q].prob[1])}</small>`,q===h)).join('');
  el('units').innerHTML=button('unit','raw','原始内积',raw)+button('unit','scaled','除以 √128',!raw);
  el('unitNote').textContent=(raw?'原始内积，未除以 √128。':'logit，即原始内积除以 √128。')+'旋转前、后均为 128 维逐距离实测均值。点选数值框切换曲线。';
  el('lo').value=lo;el('hi').value=hi;
  el('ranges').innerHTML=spans.map(([l,r],j)=>button('range',j,l+'–'+r,lo===l&&hi===r)).join('');
  el('slider').min=lo;el('slider').max=hi;
  el('jumps').innerHTML=anchors.map(x=>button('jump',x,'d='+x,x===d)).join('');
  el('view').innerHTML=button('view','phase','振幅和相位',view==='phase')+button('view','coeff','平均系数',view==='coeff');
  el('keep').checked=keep;el('drop').value=drop??'';
  el('selected').textContent=`选中 ${subset.length}/16 项${keep?' ＋ NoPE':''}`;
  const active=keep&&subset.length===16?'all':drop!==null?'drop'+drop:!keep&&subset.length===1?'only'+subset[0]:!keep&&!subset.length?'clear':'';
  el('sets').innerHTML=[['all','全选'],['only0','仅 i=0'],['only7','仅 i=7'],['drop0','去 i=0'],['drop7','去 i=7 看 428'],['clear','清空']].map(([id,s])=>button('set',id,s,id===active)).join('');
  el('scales').innerHTML=button('scale','linear','线性',scale==='linear')+button('scale','sqrt','平方根轴',scale==='sqrt');
  el('compareTitle').textContent=`Q${h} · 关键位置对照 · ${raw?'原始内积':'logit'}`;
  const winner=argmax(lines.combo);
  const label=keep?'所选实测旋转项 + NoPE':'仅所选实测旋转项';
  el('scoreCaption').textContent=`组合分数 = ${label}。${subset.length||keep?'完整窗口内组合分数最高点 d = '+winner+'。':'当前组合为空。'}移动指针或滑动上方滑块读数。`;
  let note='先逐查询做 softmax，再平均。首位比例为该距离排名第一的查询占比。';
  if(drop!==null&&lines.dp)note+=` 已加载只删除 i = ${drop} 的逐查询实测，删项平均权重在 d = ${argmax(lines.dp)} 最高。`;
  else if(!(keep&&removed.length===0))note+=' 当前组合没有对应的逐查询干预记录，仅展示原模型作参照。';
  el('weightNote').textContent=note;
}
function legend(id,keys,shown){
  el(id).innerHTML=keys.map(k=>{
    const [label,color,dash]=styles[k];
    return `<button data-line="${k}" aria-pressed="${shown.has(k)}" style="--c:${color};--wash:${color}0c"><span class="dot ${dash?'dashed':''}"></span>${label}<b id="v${k}"></b></button>`;
  }).join('');
}
function legends(){
  legend('legend',scoreKeys,bright);legend('attention',pKeys,weights);
}
function planes(){
  const phase=view==='phase';
  const labels=phase?['选 / i','Cᵢ','aᵢ','ρᵢ','固定','实测']:['选 / i','θᵢ','Āᵢ','B̄ᵢ','固定','实测'];
  el('titles').innerHTML='<tr>'+labels.map(v=>'<th>'+v+'</th>').join('')+'</tr>';
  const max=Math.max(...head.f.map(a=>a[1]));
  el('planes').innerHTML=head.f.map(([t,c,a,rho,A,B],j)=>{
    const fields=(phase?[c,a,rho]:[t,A,B]).map((v,k)=>{
      const bar=phase&&!k?` class="bar" style="--w:${100*v/max}%;--bar:${v===max?'#8dd7c5':'#cfe4f2'}"`:'';
      return `<td${bar} title="${v}">${compact(v,k===1?6:5)}</td>`;
    }).join('');
    const marks=el('individual').value!=='none'&&selected[j]?`box-shadow:inset 3px 0 ${palette[j]}`:'';
    return `<tr data-row="${j}" data-on="${+selected[j]}" title="i = ${j} · θ = ${t} · 周期 ${compact(2*Math.PI/t,7)}"><td style="${marks}"><input type="checkbox" id="f${j}" aria-label="计入 i = ${j}" ${selected[j]?'checked':''} data-check="${j}"><button data-only="${j}" title="单独查看 i = ${j}">${j}</button></td>${fields}<td id="theory${j}"></td><td id="rot${j}"></td></tr>`;
  }).join('');
}
function tableReadout(){
  const fmt=(k,x)=>logit(lines[k][x]);
  const list=[...new Set([...anchors,d])].sort((a,b)=>a-b);
  el('checkpoints').innerHTML=list.map(x=>{
    const cells=['actual','pre','fixed','nope','synth','emp','combo'].map(k=>`<td title="${lines[k][x]}">${fmt(k,x)}</td>`).join('');
    return `<tr data-go="${x}" class="${x===d?'pick':''}"><td>${button('go',x,x)}</td>${cells}<td>${percent(lines.prob[x])}</td><td>${percent(lines.top1[x])}</td></tr>`;
  }).join('');
  const r=d===1?428:d;
  const delta=a=>{const v=a[1]-a[r];return (v>0?'+':'')+v.toFixed(3)};
  el('summary').innerHTML=`<strong>d = 1 与 d = ${r} 的分差</strong>　取前者减后者<br>原模型实测 <b>${delta(lines.actual)}</b>　组合分数 <b>${delta(lines.combo)}</b><br>i = 0 贡献 ${delta(rx[0])}　i = 7 贡献 ${delta(rx[7])}　NoPE 贡献 ${delta(lines.nope)}`;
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
function nice(x){
  const order=10**Math.floor(Math.log10(x));
  return ([1,2,2.5,5,10].find(k=>k*order>=x)??10)*order;
}
function graph(id){
  const box=canvas(id);if(!box)return;
  const {ctx,w,h}=box,prob=id==='weight',left=59,right=w-22,top=13,bottom=h-32;
  const X=x=>left+(x-lo)/(hi-lo)*(right-left);
  const sqrt=prob&&scale==='sqrt';
  const tr=prob?(sqrt?v=>Math.sqrt(v):v=>v):v=>v;
  const entries=[],shown=prob?weights:bright, keys=prob?pKeys:scoreKeys;
  if(!prob&&el('individual').value!=='none'){
    const a=el('individual').value==='rot'?rx:fx;
    for(const j of subset)entries.push({a:a[j],color:palette[j],dash:false,width:1.2,minor:true});
  }
  for(const k of [...keys].reverse())if(shown.has(k)){
    const dense=hi-lo>200;
    entries.push({a:lines[k],color:styles[k][1],dash:styles[k][2],width:k==='actual'?(dense?1.55:2.7):(dense?1.15:2)});
  }
  let ymin=prob?0:Infinity,ymax=prob?0:-Infinity;
  for(const {a} of entries)for(let x=lo;x<=hi;x++){const y=tr(a[x]);ymin=Math.min(ymin,y);ymax=Math.max(ymax,y)}
  if(ymin===ymax){if(!prob)ymin-=1;ymax+=1}
  const gap=(ymax-ymin)*.075;ymax+=gap;if(!prob)ymin-=gap;
  const Y=v=>bottom-(tr(v)-ymin)/(ymax-ymin)*(bottom-top);
  geometries[id]={X,Y,entries,left,right,top,bottom};
  ctx.font='12px Menlo,Consolas,monospace';ctx.textBaseline='middle';ctx.fillStyle='#465e72';ctx.textAlign='right';
  const step=nice((ymax-ymin)/(prob?3.6:5));
  for(let j=Math.ceil(ymin/step);j<=Math.floor(ymax/step);j++){
    const val=sqrt?(j*step)**2:j*step,y=Y(val);
    line(ctx,left,y,right,y,j?'#e3eaf0':'#98adb8');
    const label=prob?compact(val*100,3)+'%':compact(val,4);
    ctx.fillText(label,left-6,y,left-8);
  }
  const freq=hi-lo<=18&&w>500?1:Math.ceil(nice((hi-lo)/Math.max(4,Math.floor((right-left)/53))));
  const ticks=[lo];for(let x=lo+freq;x<=hi-freq*.72;x+=freq)ticks.push(x);ticks.push(hi);
  line(ctx,left,bottom,right,bottom,'#b7c8d2');ctx.textAlign='center';
  for(const x of ticks){line(ctx,X(x),bottom,X(x),bottom+4,'#aabcc7');ctx.fillText(x,X(x),bottom+16)}
  for(const {a,color,dash,width,minor} of entries){
    ctx.beginPath();ctx.lineWidth=width;ctx.lineJoin='round';ctx.strokeStyle=color;
    ctx.globalAlpha=minor?.78:1;ctx.setLineDash(dash?[5,3]:[]);
    ctx.moveTo(X(lo),Y(a[lo]));for(let x=lo+1;x<=hi;x++)ctx.lineTo(X(x),Y(a[x]));ctx.stroke();
    ctx.setLineDash([]);ctx.globalAlpha=1;
    if(!minor&&hi-lo<=25)for(let x=lo;x<=hi;x++)mark(ctx,X(x),Y(a[x]),color,3);
  }
}
function cursor(id){
  const box=canvas(id+'Cursor'),geometry=geometries[id];if(!box||!geometry)return;
  const {ctx,w}=box,{X,Y,top,bottom,entries}=geometry,x=X(d);
  ctx.setLineDash([3,3]);line(ctx,x,top,x,bottom,'#52697b');ctx.setLineDash([]);
  for(const {a,color,minor} of entries)if(!minor)mark(ctx,x,Y(a[d]),color,4.3);
  const text='d = '+d;
  ctx.font='12px Menlo,Consolas,monospace';ctx.textAlign='center';ctx.textBaseline='middle';
  const bw=ctx.measureText(text).width+12,lx=Math.max(0,Math.min(w-bw,x-bw/2));
  ctx.fillStyle='#173448';ctx.fillRect(lx,bottom+4,bw,22);ctx.fillStyle='#fff';ctx.fillText(text,lx+bw/2,bottom+15);
}
function put(id,v,display){const node=el(id);node.textContent=display;node.title=v}
function inspect(){
  el('dist').value=d;el('slider').value=d;
  el('plotTitle').textContent=`Q${h} · ${raw?'内积':'logit'} · d = ${d}`;
  el('planeTitle').textContent=`逐项${raw?'内积':' logit'} · d = ${d}`;
  for(const b of el('jumps').children)b.setAttribute('aria-pressed',+b.dataset.jump===d);
  for(const k of [...scoreKeys,...pKeys])put('v'+k,lines[k][d],scoreKeys.includes(k)?logit(lines[k][d]):percent(lines[k][d]));
  for(const j of indices){put('theory'+j,fx[j][d],logit(fx[j][d]));put('rot'+j,rx[j][d],logit(rx[j][d]))}
  tableReadout();cursor('score');cursor('weight');
}
function render(){graph('score');graph('weight');inspect()}
function redraw(){rebuild();controls();legends();planes();render()}
function pickDistance(x){
  if(!Number.isFinite(x))return;
  d=Math.min(512,Math.max(0,Math.round(x)));
  if(d<lo||d>hi){[lo,hi]=windowFor(d);redraw()}else inspect();
}
function setSpan(l,r){
  if(!(Number.isInteger(l)&&Number.isInteger(r)&&0<=l&&l<r&&r<=512)){
    el('lo').value=lo;el('hi').value=hi;return;
  }
  lo=l;hi=r;
  if(d<lo||d>hi)d=lo===0?1:lo<=428&&hi>=428?428:lo;
  redraw();
}
function pointer(id,e){
  const geo=geometries[id];if(!geo)return;
  const x=e.clientX-el(id).getBoundingClientRect().left;
  const next=Math.round(lo+Math.max(0,Math.min(1,(x-geo.left)/(geo.right-geo.left)))*(hi-lo));
  if(next!==d)pickDistance(next);
}
for(const id of ['score','weight'])for(const type of ['pointerdown','pointermove']){
  el(id).addEventListener(type,e=>pointer(id,e));
}
el('slider').oninput=e=>pickDistance(+e.target.value);
el('dist').onchange=e=>pickDistance(+e.target.value);
el('dist').onkeydown=e=>{if(e.key==='Enter')pickDistance(+e.target.value)};
el('zoom').onclick=()=>setSpan(+el('lo').value,+el('hi').value);
for(const key of ['lo','hi'])el(key).onkeydown=e=>{if(e.key==='Enter')el('zoom').onclick()};
el('keep').onchange=e=>{keep=e.target.checked;toggled()};
el('individual').onchange=()=>{
  if(!bright.size&&el('individual').value==='none'){bright.add('actual');legends()}
  planes();render();
};
el('drop').innerHTML='<option value="">选择 i</option>'+indices.map(j=>`<option value="${j}">i = ${j}</option>`).join('');
el('drop').onchange=e=>{if(e.target.value!=='')preset('drop'+e.target.value)};
document.addEventListener('click',e=>{
  const node=e.target.closest('button,input[data-check],tr[data-row],tr[data-go]');if(!node)return;
  const key=Object.keys(node.dataset)[0];if(!key)return;
  const v=node.dataset[key];
  switch(key){
    case 'head': h=v;redraw();break;
    case 'jump':case 'go': pickDistance(+v);break;
    case 'range':setSpan(...spans[+v]);break;
    case 'unit':raw=v==='raw';redraw();break;
    case 'scale':scale=v;controls();render();break;
    case 'view':view=v;controls();planes();inspect();break;
    case 'check':case 'row':selected[+v]=!selected[+v];toggled();break;
    case 'only':preset('only'+v);break;
    case 'set':preset(v);break;
    case 'line':{
      const score=scoreKeys.includes(v),keys=score?scoreKeys:pKeys,shown=score?bright:weights;
      if(!shown.has(v))shown.add(v);
      else if(keys.some(k=>k!==v&&shown.has(k)))shown.delete(v);
      else if(score&&el('individual').value!=='none'&&subset.length)shown.delete(v);
      legends();render();break;
    }
  }
  if(node.tagName!=='TR')document.querySelector(`[data-${key}="${v}"]`)?.focus({preventScroll:true});
});
el('export').onclick=()=>{
  const z=raw?'raw':'logit';
  const labels=['label','d','selected','keep_nope',...scoreKeys.map(k=>k+'_'+z),'prob','top1'];
  if(lines.dp)labels.push('prob_drop'+drop);if(lines.dt)labels.push('top1_drop'+drop);
  labels.push(...indices.map(i=>'fixed_'+i+'_'+z),...indices.map(i=>'rot_'+i+'_'+z));
  const records=[labels.join(',')];
  for(const x of distances){
    const values=['L02Q'+h,x,subset.join('|'),+keep,...scoreKeys.map(k=>lines[k][x]),...pKeys.map(k=>lines[k][x]),...fx.map(a=>a[x]),...rx.map(a=>a[x])];
    records.push(values.join(','));
  }
  const url=URL.createObjectURL(new Blob([records.join('\n')+'\n'],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');a.href=url;a.download='L02Q'+h+'_'+z+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
function init(){
  const params=new URLSearchParams(location.hash.slice(1)),number=k=>Number(params.get(k));
  h=heads.includes(params.get('head'))?params.get('head'):'21';raw=params.get('unit')!=='logit';
  lo=0;hi=512;d=1;
  const option=params.get('set')||'all';
  if(/^(drop|only)([0-9]|1[0-5])$/.test(option))preset(option);
  else{
    selected=indices.map(()=>true);keep=true;el('individual').value='none';
    bright=new Set(['actual']);weights=new Set(['prob','top1']);redraw();
  }
  if(params.has('lo')&&params.has('hi'))setSpan(number('lo'),number('hi'));
  if(params.has('d'))pickDistance(number('d'));
}
window.addEventListener('resize',render);window.addEventListener('hashchange',init);
init();
</script></body></html>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root
    data = prepare(root)
    html = HTML.replace("__PAYLOAD__", json.dumps(data, allow_nan=False, separators=(",", ":")))
    target = root / "index.html"
    target.write_text(html, encoding="utf-8")
    print(f"Built {target} ({target.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
