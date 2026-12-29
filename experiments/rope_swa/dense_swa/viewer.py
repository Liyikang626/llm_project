"""Build an offline dense-frequency SWA explorer. Run python3 -B viewer.py [--root DIR]."""

import argparse
import csv
import json
import math
from pathlib import Path


WINDOWS = {"w512": 512, "d480": 480, "d512": 512, "d544": 544, "r512": 512}
FIELDS = ("u", "theta", "x", "C", "a", "rho", "mean_C", "A", "B")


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
            sample, mode = r["sample"].strip(), r["mode"].strip()
            if (sample not in ("visible", "common") or WINDOWS.get(mode) != w
                    or not 1 <= layer <= 6 or not 0 <= h < 12 or not 0 <= i < 16):
                raise ValueError(f"Invalid row index {(w, sample, layer, h, i)}")
            key = f"{sample}/{layer}/{h}/{mode}"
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
<title>0.1B · SWA 主频和旋转槽位</title>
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
nav,.pair,section{margin-bottom:14px}.pair{display:grid;grid-template-columns:minmax(425px, 0.83fr) minmax(610px, 1.17fr);gap:14px;align-items:start}
button{cursor:pointer;color:inherit;font:inherit;background:#fff;padding:5px 10px;border:1px solid #c8d8de;border-radius:6px}
button:hover{border-color:var(--teal)}button:focus-visible,a:focus-visible{outline:3px solid #2f7dc2;outline-offset:1px}
.switch button[aria-pressed=true]{color:white;background:var(--teal);border-color:var(--teal)}
.note{margin-top:7px}.label{background:var(--tint);color:var(--teal);font-weight:600;padding:3px 8px;border-radius:6px;font-size:13px}
.wrap{margin-top:10px;overflow:auto;border:1px solid var(--line);border-radius:8px}
table{border-collapse:separate;border-spacing:0;width:100%;font:13px/1.3 var(--mono);text-align:right;white-space:nowrap}
th,td{padding:0 6px;height:30px;border-bottom:1px solid #eaf0f3}
th{font-weight:600;background:#f0f5f8;color:#3a5467}
tr:last-child>*{border-bottom:0}tbody tr:nth-child(even){background:#fafcfd}
table button{display:block;width:100%;height:100%;font:inherit;color:inherit;border:none;background:transparent;border-radius:0;padding:4px 6px}
table button:focus-visible,table button:hover{outline:2px solid #173446;outline-offset:-2px}
.hit{padding:0}.active{color:white;background:var(--teal)}
.heat{text-align:center;min-width:370px;table-layout:fixed}.heat th:first-child{width:52px}
.heat th,.heat td{padding:1px}.heat button{padding:4px 2px}.heat th:first-child,.track th:first-child{position:sticky;left:0;z-index:1}
.heat td button,.chip{font-weight:650;border-radius:4px}
.heat td button[aria-pressed=true]{outline:2px solid var(--ink);outline-offset:-2px;box-shadow:inset 0 0 0 3px #fff}
.heat tfoot th,.heat tfoot td{height:26px;font-size:12px}.heat tfoot th{background:#f5f6fb}
.heat tfoot tr:first-child>*{border-top:2px solid #c6d6e0;height:31px;font-weight:bold}
.chip{font:600 13px var(--mono);display:inline-block;padding:3px 7px}
.detail{min-width:567px}.detail thead th,.track thead th{font:600 13px -apple-system,"PingFang SC",sans-serif}
.detail th:first-child,.detail td:first-child{text-align:center;width:45px}
.detail tbody tr,.track tbody tr{cursor:pointer}.detail tbody tr:hover,.track tbody tr:hover{background:#edf7f9}
.detail td:nth-child(5){width:20%}.bar{background:linear-gradient(90deg,var(--bar) var(--w),transparent var(--w))}
.chosen>*{box-shadow:inset 0 -1px var(--teal),inset 0 1px var(--teal)}
.track{min-width:1100px}.track tr>*{height:33px}.track td:nth-child(7){width:13%}
.track td:nth-child(2){text-align:center}.track th:nth-child(2){text-align:center}
.track td:last-child,.detail td:last-child{padding-right:13px}

footer p+p{margin-top:4px}footer{padding:0 4px}
@media(max-width:1150px){.pair{grid-template-columns:1fr}.card{padding:13px}}
@media(max-width:600px){h2{font-size:16px}button{padding:5px 7px}.card{padding:10px}th,td{padding:0 6px}table{font-size:12px}.row{gap:5px 8px}}
.distro{min-width:910px;table-layout:fixed;text-align:center}
.distro th:first-child{width:101px;position:sticky;left:0;z-index:1}
.distro th:last-child{width:105px}.distro td,.distro th{padding:1px 2px}
.distro td button{border-radius:4px}.distro td button[aria-pressed=true]{outline:2px solid var(--ink);outline-offset:-2px}
.distro tr>*{height:29px}.distro td:first-child{text-align:left}
.distro td button:not(.empty){font-weight:650}.empty{color:#7c91a2}
.heat tr>*{height:34px}.heat td button,.distro td button{line-height:1.2}
.mode{display:block;font-weight:400;font:11px -apple-system,"PingFang SC",sans-serif;opacity:.93;padding:2px}
.card h2{font-size:17px}.mini button{font-size:13px;padding:4px 8px}
#detail button{padding:3px 0}.detail td:not(:first-child){text-align:right}
#detail td,#detail th{padding:0 5px}.track th:first-child{width:80px;text-align:center}
.distro .match{box-shadow:inset 0 0 0 2px #ee8c37}
@media(max-width:650px){.detail{min-width:530px}#detail td,#detail th{padding:0 4px}}
</style></head>
<body><main>
<header class="between">
<div><div class="top">0.1B　/　Partial RoPE　/　局部注意力</div>
<h1>加密频率后，主峰落在哪个旋转槽位？</h1></div>
<a href="frequencies.csv" download>下载逐频结果 CSV</a>
</header>
<nav class="card">
<div class="between">
<div class="row"><b>层</b><div id="layers" class="switch"></div></div>
<div class="row"><b>统计范围</b><div id="samples" class="switch"></div></div>
</div>
<p id="scope" class="muted note" aria-live="polite"></p>
</nav>
<section class="card">
<div class="between"><h2 id="distTitle"></h2><div id="scopeSet" class="switch mini"></div></div>
<p class="muted note">每个头按最大 Cᵢ 投一票，按等效编号 u 对齐。横向看同一模型的票数分布，纵向看同一频率随窗口的变化。</p>
<div id="dist" class="wrap"></div>
<div id="targets" class="row note muted"></div>
<p id="distNote" class="muted note"></p>
</section>
<div class="pair">
<article class="card">
<div class="between"><h2 id="mapTitle"></h2><div class="switch mini" id="axes"></div></div>
<p class="muted note" id="mapNote"></p>
<div id="map" class="wrap"></div>
<p class="muted note" id="mapKey"></p>
</article>
<article class="card">
<div class="between"><h2 id="focus"></h2><div id="order" class="switch mini"></div></div>
<p class="muted note" id="peak" aria-live="polite"></p>
<div id="detail" class="wrap"></div>
<p class="muted note">绿色条标记最大 Cᵢ。点选一行，在下表对齐相同 u 的频率。可再切换为固定物理槽 i。</p>
</article>
</div>
<section class="card">
<div class="between"><h2 id="trackTitle"></h2><div id="follow" class="switch"></div></div>
<p class="muted note" id="trackNote"></p>
<div id="track" class="wrap"></div>
</section>
<footer>
<p><strong>模型对照</strong>　w512 使用历史对照 47172 的原始频率。d480、d512、d544 使用相同的加密频率表，数字表示局部窗口 W。r512 只把加密的 9 个频率在槽 6 到 14 中逆序排列。第 4 层采用全局注意力，所有模型都保留原始频率且不定义 Wθ。</p>
<p><strong>预测命中</strong>　给定候选常数 c，选择让 |ln(Wθ / c)| 最小的槽，计算主频落在该槽的头数。合计只计 d480、d512、d544 三个主实验。3.43 取自上一轮窗口实验。π、3.657210 和 4.493409 分别对应半周期、余弦方差和二维协方差的预测。</p>
<p><strong>槽位与频率</strong>　槽 i 对应第 i 和 i + 16 维。角频率 θ = 100000<sup>−u/16</sup> 弧度 / token，原表中 u = i。加密表使用 u = 0 到 5 的整数、7 + k/12（k = −6, …, 2）及 8。Wθ 是整个局部窗口覆盖的弧度，π 对应半个周期。</p>
<p><strong>测量口径</strong>　Ā、B̄ 为各位置对余弦、正弦系数的均值。Cᵢ = √(Ā² + B̄²)，aᵢ = atan2<sub>(0,2π]</sub>(B̄, Ā) / θ，单位为 token。ρᵢ = Cᵢ / E[C]，越接近 1 表示相位越一致。不同模型中相同编号的头可能承担不同功能。</p>
<p>各头 16 个 Cᵢ 齐全且峰值唯一才计票。表格中的「—」表示没有该频率、统计量无定义或数据缺失。悬停数字查看详细值。</p>
</footer>
</main><script>
'use strict';
const {windows,groups}=__DATA__;
const modes=Object.keys(windows), labels={w512:'原始',d480:'加密',d512:'加密',d544:'加密',r512:'逆序'};
const el=id=>document.getElementById(id), seq=n=>Array.from({length:n},(_,i)=>i);
const heads=seq(12), slots=seq(16), local=[1,2,3,5,6], near=seq(9).map(j=>78+j);
const targets=[['π',Math.PI],['3.43',3.43],['3.657210',3.657210],['4.493409',4.493409]];
let highlight=-1;
const valid=Number.isFinite, fmt=(v,n=6)=>valid(v)?String(+v.toPrecision(n)):'—', q=h=>'Q'+String(h).padStart(2,'0');
const uKey=u=>valid(u)?Math.round(u*12):null, asU=k=>valid(k)?fmt(k/12,5):'—';
const maximum=xs=>{const nums=xs.filter(valid);return nums.length?Math.max(...nums):null};
const median=xs=>{const s=xs.filter(valid).sort((a,b)=>a-b);return s.length?(s[(s.length-1)>>1]+s[s.length>>1])/2:null};
const heat=['#b5b6e6','#a9c6f4','#99d6ef','#8dded8','#96debd','#bacf8a','#f0dd84','#fac088','#f69f80'];
function paint(k){return !valid(k)?'#f3f6f8':heat[k-78]??(k<78?'#e6ebfb':'#f6e9db')}
for(const g of Object.values(groups)){
  const cs=g.f.map(f=>f?.[3]);
  g.max=maximum(cs);
  g.peak=cs.every(valid)&&g.max>0&&cs.indexOf(g.max)===cs.lastIndexOf(g.max)?cs.indexOf(g.max):null;
  g.u=g.f.map(f=>uKey(f?.[0]));
}
let layer=3,head=0,mode='d512',sample='visible',allLocal=true,axis='u',sort='slot',follow='peak',fixed=null;
const group=(m=mode,h=head,l=layer)=>groups[[sample,l,h,m].join('/')];
const available=m=>heads.some(h=>group(m,h));
function firstSelection(){
  if(!available(mode)) mode=modes.find(available)??mode;
  if(!group()) head=heads.find(h=>group(mode,h))??head;
}
if(Object.keys(groups).length&&!modes.some(available)){
  const [s,l]=Object.keys(groups)[0].split('/');sample=s;layer=+l;
}
firstSelection();
function selected(g){
  if(!g)return null;
  if(follow==='peak')return g.peak;
  if(follow==='slot')return fixed;
  const i=g.u.indexOf(fixed);return i>=0?i:null;
}
const btn=(type,v,label,on)=>`<button data-${type}="${v}" aria-pressed="${on}">${label}</button>`;
const chip=(v,bg='#e9eff6')=>v==='—'?'—':`<span class="chip" style="background:${bg}">${v}</span>`;
const titleHead=cols=>'<thead><tr>'+cols.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead>';
const rowLabel=(m,on)=>`<th class="hit ${on?'active':''}">${btn('mode',m,m,on)}</th>`;
function cell(v,n=6,max=null,peak=false){
  const bar=valid(v)&&max>0?` class="bar" style="--w:${100*v/max}%;--bar:${peak?'#89d6c4':'#d7e8f5'}"`:'';
  return `<td${bar} title="${valid(v)?v:'—'}">${peak?'<b>'+fmt(v,n)+'</b>':fmt(v,n)}</td>`;
}
function controls(){
  el('layers').innerHTML=seq(6).map(k=>btn('layer',k+1,k===3?'04 全局':'0'+(k+1),k+1===layer)).join('');
  el('samples').innerHTML=btn('sample','visible','实际可见范围',sample==='visible')+btn('sample','common',layer===4?'统一取样（本层全量）':'统一距离 0–128',sample==='common');
  el('scope').textContent=layer===4?'第 4 层两种取样都保留全部可见位置对。模型编号中的 W 只适用于其余各层。':
    sample==='common'?'各模型按自身窗口 W 前向计算，只有统计时统一取同一文档内距离 0 至 128 的位置对。':'前向和统计均使用模型自身的局部窗口，纳入同一文档内相对距离 0 至 W 的位置对，包含两端。';
  el('axes').innerHTML=btn('axis','u','频率 u',axis==='u')+btn('axis','slot','槽位 i',axis==='slot');
  el('order').innerHTML=btn('sort','slot','按 i 排列',sort==='slot')+btn('sort','u','按 u 排列',sort==='u');
}
function drawDistribution(){
  const wide=allLocal&&layer!==4, layers=wide?local:[layer], total=12*layers.length;
  el('distTitle').textContent=(wide?'全部局部层':'第 '+layer+' 层')+' · 主频分布（头数）';
  el('scopeSet').innerHTML=layer===4?'':btn('wide',1,'5 层汇总',wide)+btn('wide',0,'只看本层',!wide);
  const names=['模型　/　u',...near.map(asU),'其余','有效头'];
  if(layer!==4)names.push('Wθ 中位数');
  const hits=targets.map(()=>0);
  let counted=0;
  const rows=modes.map(m=>{
    const known=layers.flatMap(l=>heads.map(h=>({l,h,g:group(m,h,l)}))).filter(p=>p.g);
    const records=known.filter(({g})=>valid(g.peak)&&valid(g.u[g.peak]));
    const n=records.length;
    const ref=records.find(({g})=>g.f.every(f=>f?.[2]>0))?.g;
    let highlightKey=null;
    if(layer!==4&&m.startsWith('d')&&ref){
      counted+=n;
      targets.forEach(([,c],t)=>{
        const errors=ref.f.map(f=>Math.abs(Math.log(f[2]/c)));
        const i=errors.indexOf(Math.min(...errors));
        hits[t]+=records.filter(({g})=>g.peak===i).length;
        if(t===highlight)highlightKey=ref.u[i];
      });
    }
    const cells=near.map(k=>{
      const g=known.find(({g})=>g.u.includes(k))?.g, i=g?.u.indexOf(k);
      if(!g||!n)return '<td class="empty">—</td>';
      const winners=records.filter(({g})=>g.u[g.peak]===k), count=winners.length;
      const first=winners.find(p=>p.l===layer&&p.h===head)??winners.find(p=>p.l===layer)??winners[0];
      const style=count?`background:rgba(13,136,123,${.11+.85*Math.sqrt(count/n)});color:${count/n>.35?'white':'#142f42'}`:'';
      const title=`${m} · u = ${asU(k)} · i = ${i}${layer===4?'':' · Wθ = '+fmt(g.f[i][2])} · ${count}/${n} 个头`;
      return `<td><button data-jump="${[m,k,first?.l??layer,first?.h??head].join(',')}" class="${count?'':'empty'}${highlightKey===k?' match':''}" style="${style}" aria-pressed="${mode===m&&follow==='u'&&k===fixed}" title="${title}" aria-label="${title}">${count}</button></td>`;
    }).join('');
    const other=records.filter(({g})=>!near.includes(g.u[g.peak])).length;
    const x=median(records.map(({g})=>g.f[g.peak][2]));
    return `<tr>${rowLabel(m,m===mode)}${cells}<td>${n?other:'—'}</td><td>${known.length?n+'/'+total:'—'}</td>${layer===4?'':cell(x,5)}</tr>`;
  }).join('');
  el('dist').innerHTML=`<table class="distro">${titleHead(names)}<tbody>${rows}</tbody></table>`;
  el('targets').innerHTML=layer===4?'':'<b>三档加密窗口的预测命中</b><div class="switch mini">'+targets.map(([name],t)=>btn('highlight',t,name+'　'+(counted?hits[t]+'/'+counted:'—'),t===highlight)).join('')+'</div>点击常数用橙框标出对应频率，再点取消。';
  el('distNote').textContent='点击票数可固定该频率，有得票时会选中一个对应头。“其余”包含所有未列出的频率。'+(layer===4?'全局层在这 9 列中只有 u = 7。':'原始 w512 在这 9 列中只有 u = 7。中位数涵盖每个有效头主频的 Wθ。');
}
function drawMap(){
  const byU=axis==='u';
  el('mapTitle').textContent=`第 ${layer} 层 · 逐头主频`;
  el('mapNote').textContent='点选色块查看 16 个频率。'+(byU?'数字和颜色按 u 对齐。':'按物理槽位 i 着色，相同槽位的频率可能不同。');
  const top=modes.map(m=>`<th class="hit ${m===mode?'active':''}">${btn('mode',m,m+'<span class="mode">'+labels[m]+'</span>',m===mode)}</th>`).join('');
  const rows=heads.map(h=>{
    const cells=modes.map(m=>{
      const g=group(m,h),i=g?.peak,k=g?.u[i],f=g?.f[i];
      const title=`${m} · ${q(h)} · ${valid(i)?'i = '+i+' · u = '+asU(k)+' · C = '+fmt(g.max)+' · a = '+fmt(f[4])+' · ρ = '+fmt(f[5])+(layer===4?'':' · Wθ = '+fmt(f[2])):'无唯一主频或数据缺失'}`;
      const color=paint(byU?k:valid(i)?i+72:null);
      return `<td><button data-choose="${h},${m}" aria-pressed="${h===head&&m===mode}" title="${title}" aria-label="${title}" style="background:${color}">${byU?asU(k):i??'—'}</button></td>`;
    }).join('');
    return `<tr><th class="hit ${h===head?'active':''}">${btn('head',h,q(h),h===head)}</th>${cells}</tr>`;
  }).join('');
  const winners=modes.map(m=>{
    const rs=heads.map(h=>group(m,h)).filter(g=>valid(g?.peak));
    const votes=rs.map(g=>byU?g.u[g.peak]:g.peak).filter(valid);
    const counts=Array.from(new Set(votes),p=>[p,votes.filter(t=>t===p).length]);
    const best=maximum(counts.map(x=>x[1])), ties=counts.filter(x=>x[1]===best).map(x=>byU?asU(x[0]):x[0]);
    return `<td title="${ties.length?ties.join('、')+' · '+best+' / '+votes.length+' 头':'无有效头'}">${ties.length>1?'并列':ties[0]??'—'}</td>`;
  }).join('');
  el('map').innerHTML=`<table class="heat"><thead><tr><th>头</th>${top}</tr></thead><tbody>${rows}</tbody><tfoot><tr><th>众数</th>${winners}</tr></tfoot></table>`;
  el('mapKey').textContent=layer===4?'第 4 层的频率按实际测量值展示，Wθ 留空。':'比较 d512 与 r512 时，可切换上方的显示方式，检查主峰是否随 9 个频率一起反转。';
}
function drawDetail(){
  const g=group(),p=g?.peak,chosen=selected(g);
  el('focus').textContent=`${mode} · 第 ${layer} 层 · ${q(head)} / KV ${g?.kv_head??'—'}`;
  el('peak').innerHTML=(valid(p)?`<strong>主频 u = ${asU(g.u[p])}（i = ${p}）</strong>　C = ${fmt(g.max)}`:g?'无唯一主频或数据不齐':'暂无数据')+'　·　位置对 '+(g?.n_pairs?.toLocaleString('en-US')??'—');
  const order=sort==='u'?[...slots].sort((a,b)=>(g?.u[a]??999)-(g?.u[b]??999)):slots;
  const rows=order.map(i=>{
    const f=g?.f[i], k=g?.u[i];
    return `<tr data-slot="${i}" class="${chosen===i?'chosen':''}"><td class="hit">${btn('slot',i,i,chosen===i)}</td><td title="${f?.[0]??'—'}">${chip(asU(k),paint(k))}</td>${cell(f?.[1],6)}${cell(f?.[2],5)}${cell(f?.[3],6,g?.max,i===p)}${cell(f?.[4],6)}${cell(f?.[5],5)}</tr>`;
  }).join('');
  el('detail').innerHTML=`<table class="detail">${titleHead(['i','u','θ','Wθ','Cᵢ','aᵢ / token','ρᵢ'])}<tbody>${rows}</tbody></table>`;
}
function drawTrack(){
  const g=group(),i=selected(g),k=follow==='u'?fixed:g?.u[i],slot=follow==='slot'?fixed:i;
  el('trackTitle').textContent=`第 ${layer} 层 · ${q(head)} 的五模型对照`;
  el('follow').innerHTML=btn('follow','peak','各自主频',follow==='peak')
    +(valid(k)?btn('follow','u','固定 u = '+asU(k),follow==='u'):'')
    +(valid(slot)?btn('follow','slot','固定 i = '+slot,follow==='slot'):'');
  el('trackNote').textContent=({peak:'每行显示该头的主频。',u:'按相同 θ 对齐，若模型没有该频率则留空。',slot:'固定物理槽位，留意逆序和原始模型的 u 值。'})[follow]+'条长按本表最大 Cᵢ 统一缩放，绿色表示该行恰好是主频。点选模型可切换上表。';
  const series=modes.map(m=>{const g=group(m),i=selected(g);return {m,g,i,f:g?.f[i]}});
  const max=maximum(series.map(r=>r.f?.[3]));
  const rows=series.map(({m,g,i,f})=>{
    const values=[1,2,3,4,5,6,7,8].map(k=>cell(f?.[k],k===5?5:6,k===3?max:null,k===3&&valid(i)&&i===g?.peak)).join('');
    return `<tr data-mode="${m}" class="${mode===m?'chosen':''}">${rowLabel(m,mode===m)}<td>${windows[m]}</td><td>${i??'—'}</td><td>${chip(asU(g?.u[i]),paint(g?.u[i]))}</td>${values}<td>${g?.n_pairs?.toLocaleString('en-US')??'—'}</td></tr>`;
  }).join('');
  const cols=['模型','局部 W','i','u','θ','Wθ','Cᵢ','aᵢ / token','ρᵢ','E[C]','Ā','B̄','位置对数'];
  el('track').innerHTML=`<table class="track">${titleHead(cols)}<tbody>${rows}</tbody></table>`;
}
function draw(){controls();drawDistribution();drawMap();drawDetail();drawTrack()}
document.addEventListener('click',e=>{
  const t=e.target.closest('button,tr[data-mode],tr[data-slot]');
  if(!t)return;
  const d=t.dataset;
  if(d.layer){layer=+d.layer;firstSelection()}
  if(d.sample){sample=d.sample;firstSelection()}
  if(d.wide)allLocal=d.wide==='1';
  if(d.highlight)highlight=highlight===+d.highlight?-1:+d.highlight;
  if(d.axis)axis=d.axis;
  if(d.sort)sort=d.sort;
  if(d.choose){
    const [h,m]=d.choose.split(',');head=+h;mode=m;follow='peak';fixed=null;
  }
  if(d.jump){
    const [m,k,l,h]=d.jump.split(',');mode=m;layer=+l;head=+h;follow='u';fixed=+k;
  }
  if(d.mode)mode=d.mode;
  if(d.head)head=+d.head;
  if(d.slot&&valid(group()?.u[+d.slot])){follow='u';fixed=group().u[+d.slot]}
  if(d.follow&&d.follow!==follow){
    const g=group(), i=selected(g);
    fixed=d.follow==='slot'?i:d.follow==='u'?g?.u[i]:null;
    follow=d.follow;
  }
  const parent=t.closest('.wrap,.switch'),key=Object.keys(d)[0];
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
