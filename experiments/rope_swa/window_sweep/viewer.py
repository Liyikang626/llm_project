"""Build an offline SWA window explorer. Run python3 -B viewer.py [--root DIR]."""

import argparse
import csv
import json
import math
from pathlib import Path


WINDOWS = (128, 256, 384, 512, 768, 1024, 1536, 2048)
FIELDS = ("theta", "C", "a", "rho", "mean_C", "A", "B")


def number(value):
    if value is None or value.strip().lower() in {"", "na", "n/a", "none", "null", "—"}:
        return None
    n = float(value)
    return n if math.isfinite(n) else None


def read_data(path):
    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as src:
        for r in csv.DictReader(src):
            w, layer, h, i = (int(r[k]) for k in ("window", "layer", "head", "i"))
            sample = r["sample"].strip()
            if (sample not in ("visible", "common") or w not in WINDOWS
                    or not 1 <= layer <= 6 or not 0 <= h < 12 or not 0 <= i < 16):
                raise ValueError(f"Invalid row index {(w, sample, layer, h, i)}")
            key = f"{sample}/{layer}/{h}/{w}"
            group = groups.setdefault(key, {"f": [None] * 16})
            for field in ("kv_head", "n_pairs"):
                n = number(r[field])
                if n is not None and group.setdefault(field, int(n)) != n:
                    raise ValueError(f"Inconsistent {field} at {key}")
            if group["f"][i] is not None:
                raise ValueError(f"Duplicate frequency {key}/{i}")
            group["f"][i] = [number(r[k]) for k in FIELDS]
    return json.dumps({"windows": WINDOWS, "groups": groups}, allow_nan=False, separators=(",", ":"))


PAGE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>0.1B · SWA 窗口与 RoPE 主频</title>
<style>
:root{--ink:#182f44;--muted:#50687a;--line:#dce6eb;--teal:#00685e;--tint:#e2f4f0;--mono:Menlo,Consolas,monospace}
*{box-sizing:border-box}body{margin:0;background:#f4f7f9;color:var(--ink);font:14px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1580px;margin:auto;padding:0 clamp(12px,2.6vw,40px) 35px}
header{padding:19px 0 15px;border-top:4px solid var(--teal)}h1,h2,p{margin:0}
h1{font-size:clamp(22px,2.4vw,31px);line-height:1.35;letter-spacing:-.025em}h2{font-size:18px}
strong,.accent,a{color:var(--teal)}a{text-underline-offset:3px;text-decoration-color:#8fbab6}
.muted,small,footer{color:var(--muted);font-size:13px}.top{font-weight:650;color:var(--teal);margin-bottom:4px;letter-spacing:.04em}
.row,.between,.switch{display:flex;align-items:center;flex-wrap:wrap;gap:7px 12px}.between{justify-content:space-between}
.switch{gap:4px}.card{min-width:0;background:#fff;border:1px solid var(--line);border-radius:12px;padding:16px 18px}
nav,.pair,section{margin-bottom:14px}.pair{display:grid;grid-template-columns:1.1fr 1fr;gap:14px;align-items:start}
button{cursor:pointer;color:inherit;font:inherit;background:#fff;padding:5px 10px;border:1px solid #c8d8de;border-radius:6px}
button:hover{border-color:var(--teal)}button:focus-visible,a:focus-visible{outline:3px solid #2f7dc2;outline-offset:1px}
.switch button[aria-pressed=true]{color:white;background:var(--teal);border-color:var(--teal)}
.note{margin-top:7px}.label{background:var(--tint);color:var(--teal);font-weight:600;padding:3px 8px;border-radius:6px;font-size:13px}
.wrap{margin-top:10px;overflow:auto;border:1px solid var(--line);border-radius:8px}
table{border-collapse:separate;border-spacing:0;width:100%;font:13px/1.3 var(--mono);text-align:right;white-space:nowrap}
th,td{padding:0 8px;height:30px;border-bottom:1px solid #eaf0f3}
th{font-weight:600;background:#f0f5f8;color:#3a5467}
tr:last-child>*{border-bottom:0}tbody tr:nth-child(even){background:#fafcfd}
table button{display:block;width:100%;height:100%;font:inherit;color:inherit;border:none;background:transparent;border-radius:0;padding:4px 6px}
table button:focus-visible,table button:hover{outline:2px solid #173446;outline-offset:-2px}
.hit{padding:0}.active{color:white;background:var(--teal)}
.heat{text-align:center;min-width:455px;table-layout:fixed}.heat th:first-child{width:95px}
.heat th,.heat td{padding:1px}.heat button{padding:4px 2px}.heat th:first-child,.track th:first-child{position:sticky;left:0;z-index:1}
.heat td button,.chip{font-weight:650;border-radius:4px}
.heat td button[aria-pressed=true]{outline:2px solid var(--ink);outline-offset:-2px;box-shadow:inset 0 0 0 3px #fff}
.heat tfoot th,.heat tfoot td{height:26px;font-size:12px}.heat tfoot th{background:#f5f6fb}
.heat tfoot tr:first-child>*{border-top:2px solid #c6d6e0;height:31px;font-weight:bold}
.faded{color:#8293a0;background:#f3f6f8}.chip{font:600 13px var(--mono);display:inline-block;padding:3px 7px}
.detail{min-width:454px}.detail thead th,.track thead th{font:600 13px -apple-system,"PingFang SC",sans-serif}
.detail th:first-child,.detail td:first-child{text-align:center;width:45px}
.detail tbody tr,.track tbody tr{cursor:pointer}.detail tbody tr:hover,.track tbody tr:hover{background:#edf7f9}
.detail td:nth-child(3){width:27%}.bar{background:linear-gradient(90deg,var(--bar) var(--w),transparent var(--w))}
.chosen>*{box-shadow:inset 0 -1px var(--teal),inset 0 1px var(--teal)}
.track{min-width:865px}.track tr>*{height:33px}.track td:nth-child(4){width:18%}
.track td:nth-child(2){text-align:center}.track th:nth-child(2){text-align:center}
.track td:last-child,.detail td:last-child{padding-right:13px}
.guide{font-family:var(--mono);font-size:13px}.gap{margin-top:12px}
footer p+p{margin-top:4px}footer{padding:0 4px}
@media(max-width:1080px){.pair{grid-template-columns:1fr}.card{padding:13px}.detail{min-width:446px}}
@media(max-width:600px){h2{font-size:16px}button{padding:5px 7px}.card{padding:10px}.heat{min-width:408px}.heat th:first-child{width:83px}th,td{padding:0 6px}table{font-size:12px}.row{gap:5px 8px}}
</style>
</head>
<body><main>
<header class="between">
<div><div class="top">0.1B　/　Partial RoPE　/　8 个训练窗口</div>
<h1>SWA 窗口变化时，主频移到哪里？</h1></div>
<a href="frequencies.csv" download>下载逐频数据 CSV</a>
</header>
<nav class="card">
<div class="between">
<div class="row"><b>层</b><div class="switch" id="layers"></div></div>
<div class="row"><b>统计范围</b><div class="switch" id="samples"></div></div>
</div>
<div id="scope" class="muted note" aria-live="polite"></div>
</nav>
<div class="pair">
<article class="card">
<div class="between"><h2 id="mapTitle"></h2><span id="complete" class="label"></span></div>
<p class="muted note">色块中的数字是振幅 Cᵢ 最大的频率下标 i。点选色块，查看该头在指定窗口的全部频率。</p>
<div id="map" class="wrap"></div>
<div class="muted note" id="prediction"></div>
</article>
<article class="card" id="frequencies">
<div class="between"><h2 id="detailTitle"></h2><span class="label" id="kv"></span></div>
<p id="detailNote" class="muted note" aria-live="polite"></p>
<div id="detail" class="wrap"></div>
<p class="muted note">色条按当前头的最大 Cᵢ 缩放。点选任意一行，在下表追踪该频率。</p>
</article>
</div>
<section class="card">
<div class="between"><h2 id="trackTitle"></h2><div class="switch" id="follow"></div></div>
<p class="muted note" id="trackNote"></p>
<div id="track" class="wrap"></div>
</section>
<footer>
<p><b>测量口径</b>　θᵢ = 100000<sup>−i/16</sup> 弧度 / token。Ā、B̄ 是对位置对取平均后的余弦、正弦系数。Cᵢ = √(Ā² + B̄²)，aᵢ = atan2<sub>(0,2π]</sub>(B̄, Ā) / θᵢ，单位为 token。ρᵢ = Cᵢ / E[C]，越接近 1 表示相位越一致。</p>
<p><b>如何比较</b>　各列对应不同训练窗口的模型。同层同编号的头可能学到不同功能。横向比较前可先看本层众数，再检查逐头差异。</p>
<p>「—」表示数据缺失、统计量无定义或主频无法唯一确定。16 个振幅齐全且最大值唯一时才统计主频。悬停数值可查看完整精度。</p>
</footer>
</main>
<script>
'use strict';
const {windows:ws,groups}=__DATA__;
const el=id=>document.getElementById(id), seq=n=>Array.from({length:n},(_,i)=>i);
const heads=seq(12), freqs=seq(16), constants=[['π',Math.PI],['3.657210',3.657210],['4.493409',4.493409]];
const names={visible:'实际可见范围',common:'统一距离 0–128'};
const colors=['#f4f5f7','#e9eef6','#e3dff4','#d2c7ec','#c6b3e4','#c6ddf4','#89bbe6','#90d9cd','#f5dd89','#f7b07c','#ee99a3','#dea5c8','#a1cf86','#b3c6cb','#d5c1a9','#d9d9d9'];
const valid=Number.isFinite, q=h=>'Q'+String(h).padStart(2,'0'), fmt=(v,n=6)=>valid(v)?String(Number(v.toPrecision(n))):'—';
const maxOf=vs=>{const ns=vs.filter(valid);return ns.length?Math.max(...ns):null};
const position=(w,c)=>16*Math.log(w/c)/Math.log(100000);
for(const g of Object.values(groups)){
  const cs=g.f.map(f=>f?.[1]);
  g.max=maxOf(cs);
  g.peak=cs.every(valid)&&g.max>0&&cs.indexOf(g.max)===cs.lastIndexOf(g.max)?cs.indexOf(g.max):null;
}
let layer=3,head=0,win=512,sample='visible',fixed=null;
const group=(w=win,h=head)=>groups[[sample,layer,h,w].join('/')];
const available=w=>heads.some(h=>group(w,h));
function firstSelection(){
  if(!available(win)) win=ws.find(available)??win;
  if(!group()) head=heads.find(h=>group(win,h))??head;
}
if(Object.keys(groups).length&&!ws.some(available)){
  const [s,l]=Object.keys(groups)[0].split('/'); sample=s; layer=+l;
}
firstSelection();
const toggle=(key,value,label,on)=>`<button data-${key}="${value}" aria-pressed="${on}">${label}</button>`;
const chip=i=>valid(i)?`<span class="chip" style="background:${colors[i]}">${i}</span>`:'—';
function cell(v,n=6,max=null,peak=false){
  const bar=valid(v)&&max>0?` class="bar" style="--w:${100*v/max}%;--bar:${peak?'#89d6c4':'#d7e8f5'}"`:'';
  return `<td${bar} title="${valid(v)?v:'—'}">${peak?'<b>'+fmt(v,n)+'</b>':fmt(v,n)}</td>`;
}
function controls(){
  el('layers').innerHTML=seq(6).map(k=>toggle('layer',k+1,k===3?'04 全局':'0'+(k+1),k+1===layer)).join('');
  el('samples').innerHTML=Object.entries(names).map(([s,name])=>toggle('sample',s,layer===4&&s==='common'?'统一取样（本层全量）':name,s===sample)).join('');
  el('scope').textContent=layer===4?'第 4 层使用全局注意力。W 指同一模型中其他层的训练窗口。两种范围都保留本层全部可见位置，不套用 SWA 预测。':
    (sample==='common'?'各模型仍以自身的 W 前向计算，仅将统计范围统一为距离 0 至 128。':'每个模型按自身的 SWA 窗口 W 前向计算，统计同一文档内相对距离 0 至 W 的位置对，包含两端。');
}
function drawMap(){
  el('mapTitle').textContent='第 '+layer+' 层 · '+(layer===4?'全局':'局部')+'注意力主频';
  el('complete').textContent=ws.filter(w=>heads.every(h=>group(w,h)?.f.every(f=>valid(f?.[1])))).length+' / 8 个窗口振幅齐全';
  const top=ws.map(w=>`<th class="hit ${w===win?'active':''}">${toggle('win',w,w,w===win)}</th>`).join('');
  const rows=heads.map(h=>{
    const cells=ws.map(w=>{
      const g=group(w,h),i=g?.peak;
      const title=`${q(h)} · W = ${w} · ${valid(i)?'i = '+i+' · C = '+fmt(g.max)+' · a = '+fmt(g.f[i][2])+' · ρ = '+fmt(g.f[i][3]):'无唯一主频或数据缺失'}`;
      return `<td><button data-choose="${h},${w}" aria-pressed="${h===head&&w===win}" title="${title}" aria-label="${title}" style="background:${colors[i]??'#f3f6f8'}">${i??'—'}</button></td>`;
    }).join('');
    return `<tr><th class="hit ${h===head?'active':''}">${toggle('head',h,q(h),h===head)}</th>${cells}</tr>`;
  }).join('');
  const modes=ws.map(w=>{
    const peaks=heads.map(h=>group(w,h)?.peak).filter(valid);
    const counts=freqs.map(i=>peaks.filter(p=>p===i).length), best=Math.max(...counts);
    const winners=freqs.filter(i=>counts[i]===best);
    return `<td title="${best?'最多 '+best+' / '+peaks.length+' 个有效头 · i = '+winners.join('、'):'无数据'}">${!best?'—':winners.length===1?chip(winners[0]):'并列'}</td>`;
  }).join('');
  const pred=layer===4?'':constants.map(([name,c])=>`<tr><th>${name}</th>`+ws.map(w=>{
    const x=position(w,c),i=Math.round(x);
    return `<td title="W = ${w} · 取整前 ${x.toFixed(5)}">${chip(i)}</td>`;
  }).join('')+'</tr>').join('');
  el('map').innerHTML=`<table class="heat"><thead><tr><th>头 ＼ W</th>${top}</tr></thead><tbody>${rows}</tbody><tfoot><tr><th>实测众数</th>${modes}</tr>${pred}</tfoot></table>`;
  el('prediction').innerHTML=layer===4?'众数统计本层有唯一主频的头。悬停可查看票数。':
    '<b>理论预测</b>　末三行分别把左侧常数 c 代入 <span class="guide">16 ln(W/c) / ln(100000)</span>，取最近整数。预测只依赖训练窗口，即使尚无实测值也会显示。悬停众数看票数，悬停预测看取整前的值。';
}
function drawDetail(){
  const g=group(), peak=g?.peak;
  el('detailTitle').textContent=`第 ${layer} 层 · ${q(head)} · W = ${win}`;
  el('kv').textContent='KV '+(g?.kv_head??'—');
  const pairs=g?.n_pairs?.toLocaleString('en-US')??'—';
  el('detailNote').innerHTML=(valid(peak)?`<strong>主频 i = ${peak}</strong>　C = ${fmt(g.max)}`:g?'无唯一主频或振幅不全':'暂无数据')+'　·　位置对 '+pairs;
  const rows=freqs.map(i=>{
    const f=g?.f[i], chosen=i===(fixed??peak);
    return `<tr data-freq="${i}" class="${chosen?'chosen':''}"><td class="hit">${toggle('freq',i,chip(i),chosen)}</td>${cell(f?.[0],7)}${cell(f?.[1],6,g?.max,i===peak)}${cell(f?.[2],7)}${cell(f?.[3],5)}</tr>`;
  }).join('');
  el('detail').innerHTML=`<table class="detail"><thead><tr><th>i</th><th>θᵢ</th><th>Cᵢ</th><th>aᵢ / token</th><th>ρᵢ</th></tr></thead><tbody>${rows}</tbody></table>`;
}
function drawTrack(){
  const follow=fixed===null, target=fixed??group()?.peak;
  el('trackTitle').textContent=`第 ${layer} 层 · ${q(head)} 跨窗口变化`;
  el('follow').innerHTML=toggle('follow','peak','追踪各窗口主频',follow)+(valid(target)?toggle('follow',target,'固定 i = '+target,!follow):'');
  el('trackNote').textContent=(follow?'每行取该窗口的主频，i 可以不同。':'各行使用同一 i，绿色条表示该频率恰好是该窗口的主频。')+'条长按本表最大 Cᵢ 统一缩放。点选行可切换上表窗口。';
  const series=ws.map(w=>{const g=group(w),i=fixed??g?.peak;return {w,g,i,f:g?.f[i]}});
  const max=maxOf(series.map(r=>r.f?.[1]));
  const rows=series.map(({w,g,i,f})=>{
    const values=[1,2,3,4,5,6].map(k=>cell(f?.[k],k===3?5:6,k===1?max:null,k===1&&valid(i)&&i===g?.peak)).join('');
    return `<tr data-win="${w}" class="${win===w?'chosen':''}"><th class="hit ${win===w?'active':''}">${toggle('win',w,w,w===win)}</th><td>${chip(i)}</td>${cell(f?.[0])}${values}<td>${g?.n_pairs?.toLocaleString('en-US')??'—'}</td></tr>`;
  }).join('');
  const columns=['W','i','θᵢ','Cᵢ','aᵢ / token','ρᵢ','E[C]','Ā','B̄','位置对数'];
  el('track').innerHTML=`<table class="track"><thead><tr>${columns.map(c=>'<th>'+c+'</th>').join('')}</tr></thead><tbody>${rows}</tbody></table>`;
}
function draw(){controls();drawMap();drawDetail();drawTrack()}
document.addEventListener('click',event=>{
  const t=event.target.closest('button,tr[data-win],tr[data-freq]');
  if(!t)return;
  const d=t.dataset;
  if(d.layer){layer=+d.layer;firstSelection()}
  if(d.sample){sample=d.sample;firstSelection()}
  if(d.choose)[head,win]=d.choose.split(',').map(Number);
  if(d.win)win=+d.win;
  if(d.head)head=+d.head;
  if(d.freq)fixed=+d.freq;
  if(d.follow)fixed=d.follow==='peak'?null:+d.follow;
  const parent=t.closest('.wrap,.switch'), key=Object.keys(d)[0];
  draw();
  if(t.tagName==='BUTTON')parent?.querySelector(`button[data-${key}="${d[key]}"]`)?.focus({preventScroll:true});
});
draw();
</script></body></html>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    root = parser.parse_args().root
    page = PAGE.replace("__DATA__", read_data(root / "frequencies.csv"))
    (root / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
