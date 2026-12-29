"""Build a standalone index.html from frequencies.csv, heads.csv, and dims.csv.

Run python3 -B viewer.py (optionally --root DIR). No external libraries or network.
"""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ('baseline','partial47172','drop78')
RELEASED = (7,23,8,24)
ORIGINAL = tuple(range(32,128))


def read_data(root):
    """Pack model × layer × head in index order. Slots 7/8 stay null after removal."""
    def read(name, index=None):
        table={}
        with (root/f'{name}.csv').open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                m=MODELS.index(r['model'])
                l,h,kv,count=(int(r[k]) for k in ['layer','head','kv_head','n_pairs'])
                if not (1<=l<=6 and 0<=h<12 and kv==h//3 and count==(658159463 if l==4 else 195817384)):
                    raise ValueError(f'Invalid {name} row {(m,l,h)}')
                key=(m,l,h)
                if index:
                    k=int(r[index])
                    if (key,k) in table: raise ValueError(f'Duplicate {name} row {key} {k}')
                    table[key,k]=r
                elif key in table: raise ValueError(f'Duplicate head {key}')
                else: table[key]=r
        return table
    def optional(v):
        return None if v.strip().lower() in ('','na','nan','none') else float(v)
    hs,fs,ds=read('heads'),read('frequencies','i'),read('dims','j')
    if (len(hs),len(fs),len(ds))!=(216,3336,20976): raise ValueError('Unexpected CSV sizes')
    theta=[float(fs[(0,1,0),i]['theta']) for i in range(16)]
    data=[]
    for m in range(3):
        for l in range(1,7):
            reduced=m==2 and l!=4
            for h in range(12):
                k=m,l,h
                hsrow=hs[k]
                freqs=[None]*16
                for i in range(16):
                    if reduced and i in (7,8): continue
                    r=fs[k,i]
                    if float(r['theta'])!=theta[i] or not math.isclose(theta[i],100000**(-i/16),rel_tol=1e-11):
                        raise ValueError(f'Wrong frequency {k} {i}')
                    freqs[i]=[float(r['C']),optional(r['a']),optional(r['rho'])]
                peak=max((i for i,v in enumerate(freqs) if v is not None),key=lambda i:freqs[i][0])
                if peak!=int(hsrow['peak_i']) or not math.isclose(freqs[peak][0],float(hsrow['peak_C'])):
                    raise ValueError(f'Peak disagrees with heads.csv at {k}')
                vals=[float(ds[k,j]['mean_qk']) for j in ORIGINAL + (RELEASED if reduced else ())]
                sums=[float(hsrow[g+'_sum']) for g in ('original_nope','released','nope')]
                for a,b in zip((vals[:96],vals[96:],vals),sums):
                    if not math.isclose(math.fsum(a),b,abs_tol=1e-9):
                        raise ValueError(f'NoPE sum disagrees with heads.csv at {k}')
                data.append(dict(f=freqs,j=vals,sum=sums,peak=peak))
    return json.dumps({'theta':theta,'data':data},allow_nan=False,separators=(',',':'))


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>0.1B · 去掉 i = 7、8 后的逐头测量</title>
<style>
:root{--ink:#152e42;--sub:#4a6273;--line:#dbe5ed;--teal:#00695f;--amber:#8d4607;--mono:Menlo,Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;background:#f4f7f9;color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1610px;padding:20px clamp(12px,3vw,44px) 35px;margin:auto}
header{border-top:4px solid var(--teal);padding:16px 0}h1,h2,h3,p{margin:0}
h1{font-size:clamp(21px,2.1vw,31px);line-height:1.35;letter-spacing:-.03em}h2{font-size:19px}h3{font-size:16px}
a{color:#09635e;text-decoration:underline;text-decoration-color:#aecac7;text-underline-offset:3px}a:hover{text-decoration-color:currentColor}
.sub,footer,small{font-size:13px;color:var(--sub)}header p{margin-top:6px;font-size:14px;color:var(--sub)}
.row,.between,nav{display:flex;align-items:center;gap:7px 14px;flex-wrap:wrap}.between{justify-content:space-between}
nav{font-size:14px}.panel{border:1px solid var(--line);border-radius:12px;background:#fff;padding:16px 19px;margin-bottom:14px}
button{cursor:pointer;font:inherit;color:var(--ink);background:#fff;border:1px solid #ccd9e1;padding:6px 10px;border-radius:7px}
button:hover{border-color:var(--teal)}button:focus-visible,a:focus-visible{outline:3px solid #2884b6;outline-offset:2px}
button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:white}
#layers{display:flex;flex-wrap:wrap;gap:5px}#layers button{font-size:14px;padding:6px 11px}
#heads{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:5px;margin-top:10px}
#heads button{font:600 14px var(--mono);padding:6px 0}
#heads span{display:block;font-size:12px;font-weight:400;margin-top:4px;color:var(--sub)}
#heads .changed span{color:var(--teal);font-weight:700}#heads [aria-pressed=true] span{color:#fff}
#guide{margin-top:9px}.badge{color:var(--teal);font-weight:650}
.m0{--fg:#2c5992;--wash:#ebf1fa;--bar:#b2caf0}
.m1{--fg:#76469a;--wash:#f3edfa;--bar:#d9c5ed}
.m2{--fg:#00695f;--wash:#e4f5ef;--bar:#98d7c6}
#overview{font-size:14px;margin:8px 0 12px}.summary{font-weight:650;color:var(--fg)}
.wrap{overflow:auto;max-width:100%;border:1px solid var(--line);border-radius:8px}
table{width:100%;border-spacing:0;white-space:nowrap;text-align:right;font:13px/1.35 var(--mono)}
th,td{padding:6px 10px;border-bottom:1px solid #e3ebf0}
tr:last-child td{border-bottom:0}
th{font:600 13px/1.4 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;background:#eff4f7;color:#385064}
thead th[class^=m],thead th[data-k]{color:var(--fg);background:var(--wash)}
#freq thead tr:first-child th[class^=m]{background:var(--fg);color:white;text-align:left;font-size:14px;padding:9px 12px}
.pill{float:right;font:600 13px/1.5 var(--mono)}
#freq{min-width:1100px;table-layout:fixed}
#freq td{padding:6px 5px}
#freq .i{width:45px}#freq .theta{width:126px}
#freq .i,#freq td:first-child,.dim td:first-child,.dim th:first-child{text-align:center;color:var(--sub);font-weight:600}
#freq td:first-child,#freq thead tr:first-child th:first-child,#freq td:nth-child(2),#freq th.theta{position:sticky;z-index:1;left:0;background:#f5f8fa}
#freq td:nth-child(2),#freq th.theta{left:45px;border-right:1px solid var(--line)}
#freq tbody td:first-child{background:#ecf2f6}
#freq td[data-first],#freq th[data-first]{border-left:1px solid #cbd9e1}
#freq td.bar{position:relative;isolation:isolate}
.bar:before{content:"";position:absolute;inset:4px auto 4px 0;width:var(--size);background:var(--bar);opacity:.76;z-index:-1}
.bar.peak{color:var(--fg);font-weight:700;box-shadow:inset 0 0 0 2px var(--fg)}
.peak:before{opacity:1}#freq .missing{color:var(--amber);background:#fff1d9;text-align:center;font:600 13px -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}
#freq tr.transferred td:first-child{color:var(--amber);background:#ffe9bd}
tbody tr:nth-child(even){background:#f8fafb}tbody tr:hover{background:#edf5f8}
#freq tbody tr:hover td{box-shadow:inset 0 1px #83afa9,inset 0 -1px #83afa9}
#freq tbody tr:hover td.peak{box-shadow:inset 0 0 0 2px var(--fg)}
.legend{margin:10px 0;display:flex;align-items:center;gap:10px 16px;flex-wrap:wrap}
.legend label{display:inline-flex;gap:5px;align-items:center;cursor:pointer}input[type=checkbox]{accent-color:var(--teal)}
#totals{min-width:760px}#totals td:first-child,#totals th:first-child{text-align:left;font-family:inherit}
#totals th:not(:first-child){width:23%}#totals .extra td{background:#fff4df;color:var(--amber)}
#totals td.empty{color:#657889;font:13px -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}
#totals tr.total{font-weight:700;background:#e6f5f0;color:#005c52}
.dims{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
.dim{min-width:350px;table-layout:fixed;font-size:12px}.dim th:first-child{width:40px}
.dim td,.dim th{padding:6px 5px}.dim td:first-child{background:#eff4f7}.dim tr:hover td{box-shadow:inset 0 1px #7fa9a6,inset 0 -1px #7fa9a6}
footer{line-height:1.8}footer p{margin-top:8px}
@media(max-width:1280px){.dims{grid-template-columns:repeat(2,minmax(0,1fr))}.dim{font-size:13px}#heads{grid-template-columns:repeat(6,minmax(0,1fr))}}
@media(max-width:820px){.dims{grid-template-columns:1fr}main{padding:10px 10px 30px}.panel{padding:14px 11px}#layers button{padding:6px 9px}#heads{grid-template-columns:repeat(4,minmax(0,1fr))}.dim{font-size:12px;min-width:322px}.dim th:first-child{width:30px}}
</style></head>
<body><main>
<header>
<div class="between"><h1>0.1B · 去掉 i = 7、8 后的逐头测量</h1><nav><a href="val_loss.png">验证损失</a><a href="peak_frequencies.png">峰值频率分布</a><a href="../pair_distance/index.html">固定两对 token</a></nav></div>
<p>第 1、2、3、5、6 层将坐标对 (7, 23) 和 (8, 24) 转入 NoPE，保留其余频率。第 4 层保留全部 16 对。三个模型的内积均在缩放前测量。</p>
</header>
<section class="panel">
<div class="between"><div id="layers" role="group" aria-label="选择注意力层"></div><span class="sub" id="info"></span></div>
<div id="heads" role="group" aria-label="选择查询头"></div>
<p id="guide" class="sub"></p>
</section>
<section class="panel">
<div class="between"><h2 id="title">旋转频率</h2><a id="figure" href="figures/layer_1.png">查看本层高清图</a></div>
<p id="overview" aria-live="polite"></p>
<div class="wrap">
<table id="freq" aria-label="三个模型的逐频率振幅、相位峰值和相位一致性"><thead id="ftop"></thead><tbody id="fbody"></tbody></table>
</div>
<div class="legend sub"><span>边框标出各模型最大的 C。三个模型共用条长尺度。</span><label><input id="root" type="checkbox">用平方根放大小振幅</label><span id="scale"></span></div>
<p class="sub">θᵢ = 100000<sup>−i/16</sup>，单位为弧度/token。先在所有可见位置对上分别平均 A、B，再求 C = √(Ā² + B̄²)。a 取最小严格正峰值位置，单位为 token。ρ 是 C 除以单对振幅的均值。指向数值可查看完整精度。</p>
</section>
<section class="panel">
<div class="between"><h2>NoPE 逐维内积与合计</h2><span id="dimcount" class="sub"></span></div>
<p class="sub legend">每个坐标展示带符号均值 E[qⱼkⱼ]。合计为各坐标均值之和。重训模型在局部层多出 4 个 NoPE 坐标。</p>
<div class="wrap"><table id="totals" aria-label="NoPE 汇总和转入的四个维度"><thead></thead><tbody></tbody></table></div>
<div class="between" style="margin:16px 0 10px"><h3>原有 96 个坐标 · j = 32–127</h3><span class="sub">蓝色为正，橘色为负。颜色深浅表示绝对值，共用当前查询头的尺度。</span></div>
<div class="dims" id="dims"></div>
</section>
<footer>
<nav><b>高清图</b><a href="figures/layer_1.png">第 1 层</a><a href="figures/layer_2.png">第 2 层</a><a href="figures/layer_3.png">第 3 层</a><a href="figures/layer_4.png">第 4 层</a><a href="figures/layer_5.png">第 5 层</a><a href="figures/layer_6.png">第 6 层</a></nav>
<nav><b>数据表</b><a href="frequencies.csv">逐频率</a><a href="heads.csv">逐头合计</a><a href="dims.csv">逐维内积</a></nav>
<p>同一批 32 条验证样本。层编号从 1 开始，查询头、KV 头、频率和维度编号从 0 开始。三模型按相同头编号并排，独立训练后同编号的头可能承担不同功能。</p>
</footer>
</main>
<script type="application/json" id="data">__JSON__</script>
<script>
'use strict';
const $=id=>document.getElementById(id),{theta,data}=JSON.parse($('data').textContent);
const names=['原始 Partial','配套 Partial 47172','去掉 i=7、8 重训'];
const fmt=(v,n=6)=>v===null?'NA':v===0?'0':Math.abs(v)<1e-4?v.toExponential(n-1):String(+v.toPrecision(n));
const q=h=>'Q'+String(h).padStart(2,'0'),arr=(n,f)=>Array.from({length:n},(_,i)=>f(i));
let layer=0,head=0,current;
function selectButtons(place,n,fn){
 return arr(n,i=>{const b=document.createElement('button');b.onclick=()=>fn(i);$(place).append(b);return b});
}
const ls=selectButtons('layers',6,i=>{layer=i;render()});
const hs=selectButtons('heads',12,i=>{head=i;render()});
function models(h){return arr(3,m=>data[72*m+12*layer+h])}
function cell(v,n=6,extra=''){
 return '<td title="'+(v===null?'未定义':v)+'" '+extra+'>'+fmt(v,n)+'</td>';
}
function frequencies(){
 const max=Math.max(...current.map(o=>o.f[o.peak][0]))||1;
 const sqrt=$('root').checked;
 $('scale').textContent='满条 C = '+fmt(max)+'，'+(sqrt?'条长与 √C 成正比':'条长与 C 成正比');
 $('ftop').innerHTML='<tr><th class="i" rowspan="2">i</th><th class="theta" rowspan="2">θᵢ</th>'+
  current.map((r,m)=>'<th colspan="3" class="m'+m+'">'+names[m]+'<span class="pill">峰值 i = '+r.peak+'</span></th>').join('')+'</tr><tr>'+
  current.map((_,m)=>'<th class="m'+m+'" data-first>C</th><th class="m'+m+'">a</th><th class="m'+m+'">ρ</th>').join('')+'</tr>';
 $('fbody').innerHTML=theta.map((t,i)=>{
  const rel=!current[2].f[i];
  return '<tr class="'+(rel?'transferred':'')+'"><td>'+i+'</td>'+cell(t,7)+current.map((r,m)=>{
   if(!r.f[i])return '<td class="missing" colspan="3">坐标 '+i+'、'+(i+16)+' 已转入 NoPE</td>';
   const [v,a,rho]=r.f[i],share=v/max;
   const style='data-first class="m'+m+' bar'+(r.peak===i?' peak':'')+'" style="--size:'+(100*(sqrt?Math.sqrt(share):share))+'%"';
   return cell(v,6,style)+cell(a)+cell(rho,5);
  }).join('')+'</tr>';
 }).join('');
}
function dimensions(){
 const table=$('totals'),local=layer!==3;
 table.querySelector('thead').innerHTML='<tr><th>坐标 j</th>'+names.map((s,m)=>'<th class="m'+m+'">'+s+'</th>').join('')+'</tr>';
 let html='<tr><td>原有 96 维合计</td>'+current.map(r=>cell(r.sum[0],8)).join('')+'</tr>';
 if(local){
  [7,23,8,24].forEach((j,k)=>{
   html+='<tr><td>j = '+j+'（来自 i = '+(j%16)+'）</td><td class="empty">参与旋转</td><td class="empty">参与旋转</td>'+cell(current[2].j[k+96],8)+'</tr>';
  });
  html+='<tr class="extra"><td>转入的 4 维合计</td><td>—</td><td>—</td>'+cell(current[2].sum[1],8)+'</tr>';
 }
 table.querySelector('tbody').innerHTML=html+'<tr class="total"><td>全部 NoPE 合计</td>'+current.map(r=>cell(r.sum[2],8)).join('')+'</tr>';
 $('dimcount').textContent=local?'原始与配套各 96 维，重训 100 维':'三个模型均为 96 维';
 const mx=Math.max(...current.flatMap(r=>r.j.slice(0,96).map(Math.abs)))||1;
 $('dims').innerHTML=arr(3,g=>{
  const ths=['原始','47172','重训'].map((s,m)=>'<th class="m'+m+'" title="'+names[m]+'">'+s+'</th>').join('');
  const body=arr(32,i=>{
   const k=32*g+i;
   return '<tr><td>'+(32+k)+'</td>'+current.map(r=>{
    const v=r.j[k],rgb=v>=0?'58,151,204':'224,113,54';
    return cell(v,5,'style="background:rgba('+rgb+','+(.47*Math.sqrt(Math.abs(v)/mx))+')"');
   }).join('')+'</tr>';
  }).join('');
  return '<div class="wrap"><table class="dim" aria-label="NoPE 坐标 '+(32+32*g)+' 到 '+(63+32*g)+'"><thead><tr><th>j</th>'+ths+'</tr></thead><tbody>'+body+'</tbody></table></div>';
 }).join('');
}
function render(){
 current=models(head);const local=layer!==3;
 ls.forEach((btn,l)=>{btn.setAttribute('aria-pressed',String(l===layer));btn.textContent='第 '+(l+1)+' 层'+(l===3?' · 全局':'')});
 let changed=0;
 hs.forEach((btn,h)=>{
  const [,ref,drop]=models(h),diff=ref.peak!==drop.peak;changed+=Number(diff);
  btn.setAttribute('aria-pressed',String(h===head));btn.classList.toggle('changed',diff);
  btn.innerHTML=q(h)+'<span>'+ref.peak+' → '+drop.peak+'</span>';
 });
 $('guide').innerHTML='按钮下方为峰值频率编号 i，按配套 47172 → 重训排列。本层有 <b class="badge">'+changed+' / 12</b> 个同编号头的峰值不同。';
 $('info').textContent=(local?'SWA · 每头 195,817,384 个位置对':'全局 · 每头 658,159,463 个位置对');
 $('title').textContent='第 '+(layer+1)+' 层　/　'+q(head)+'　/　KV'+Math.floor(head/3)+'　·　旋转频率';
 $('figure').href='figures/layer_'+(layer+1)+'.png';
 $('overview').innerHTML=current.map((r,m)=>'<span class="summary m'+m+'">'+names[m]+'　i = '+r.peak+'，C = '+fmt(r.f[r.peak][0])+'</span>').join('　 / 　');
 frequencies();dimensions();
}
$('root').onchange=frequencies;
render();
</script>
</body></html>
'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    root=p.parse_args().root
    html=PAGE.replace('__JSON__',read_data(root))
    dest=root/'index.html'
    dest.write_text(html,encoding='utf-8')
    print('Validated 216 heads, 3336 frequencies, 20976 dimensions.',dest,dest.stat().st_size,'bytes')


if __name__=='__main__':
    main()
