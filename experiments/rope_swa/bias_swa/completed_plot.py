"""Create a single-file interactive report and completed-only CSV from the matched SWA study."""
from pathlib import Path
from html import escape
import json, csv, math, statistics
base=Path(__file__).resolve().parent
r=base/'report/s42'
def rows(name):
    with (r/name).open() as f: return list(csv.DictReader(f))
s={a['mode']:a for a in rows('summary.csv') if a['logged_step']=='3815' and a['val_loss']}
hist=rows('history.csv')
steps=[int(a['step']) for a in hist]
assert steps==list(range(200,3801,200))+[3815]
score={m:float(x['val_loss']) for m,x in s.items()}
order=sorted(s,key=score.get)
vals={m:[float(row[m]) for row in hist] for m in s}
assert all(len(v)==20 and abs(v[-1]-score[m])<1e-6 for m,v in vals.items())
assert 'A' in s
ref=vals['A']
diff={m:[(y-x)*1000 for x,y in zip(ref,v)] for m,v in vals.items()}
with (r/'completed_curves.csv').open('w',newline='') as f:
    w=csv.writer(f); w.writerow(['step',*s]);w.writerows([[t,*[vals[m][i] for m in s]] for i,t in enumerate(steps)])
best=order[0]; runs=0
for i in reversed(range(len(steps))):
    if min(s,key=lambda m:vals[m][i])==best:runs+=1
    else:break
print('Completed:',order,'max |log - reload|',max(abs(score[m]-vals[m][-1]) for m in s),'final consecutive wins:',runs)
col=dict(A='#42566c',B='#8e7357',C='#2779b8',D='#6851ba',E='#008265',F='#d97c0c',G='#c04452',H='#9c4482')
style=dict(A='',B='5 5',C='10 5',D='4 4',E='',F='',G='9 5',H='3 5')
design=dict(A='0–15　无偏置',B='0–7　 无偏置',C='0–7　 固定 ALiBi',D='0–15　固定 ALiBi',E='0–7　 可学习 ALiBi',F='0–7　 可学习正余弦',G='0–6　 可学习正余弦',H='0–6　 可学习正余弦与频率')
ink='#132e40'; sub='#526d7c'; light='#dce5e8'; teal='#007a67'
W,H=1440,1030
o=[];add=o.append
def text(x,y,t,sz=18,c=ink,bold=400,align='start',ext=''):
    add(f'<text x="{x}" y="{y}" fill="{c}" font-size="{sz}" font-weight="{bold}" text-anchor="{align}" {ext}>{escape(str(t))}</text>')
def line(x,y,X,Y,c=light,w=1.2,dash=''):
    add(f'<path d="M{x},{y}L{X},{Y}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash or "none"}" fill="none"/>')
def rect(x,y,w,h,c,rad=0,ext=''):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{c}" {ext}/>')
def marker(x,y,m,sz=4.1):
    c=col[m]
    if m in 'DG':
        add(f'<rect x="{x-sz}" y="{y-sz}" width="{2*sz}" height="{2*sz}" rx="1" fill="white" stroke="{c}" stroke-width="2"/>')
    elif m=='H':
        add(f'<path d="M{x},{y-sz-1.5}l{sz+1.5},{sz+1.5}l-{sz+1.5},{sz+1.5}l-{sz+1.5},-{sz+1.5}Z" fill="{c}" stroke="white" stroke-width="1.1"/>')
    else:
        fill='white' if m in 'CF' else c
        add(f'<circle cx="{x}" cy="{y}" r="{sz}" fill="{fill}" stroke="{c if fill=="white" else "white"}" stroke-width="{2.1 if fill=="white" else 1.2}"/>')
add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="0.1B SWA 512 已完成实验的验证损失与相对 A 组的差值">')
add('<style>text{font-family:"Helvetica Neue","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums} .trace{transition:opacity .12s} .row{cursor:pointer} .row:hover .bg,.row.picked .bg{fill:#e7f1f6}.muted{opacity:.09}.row.muted{opacity:.35}.zone{cursor:crosshair}</style>')
rect(0,0,W,H,'#ffffff')
rect(0,0,W,7,teal)
text(52,53,'0.1B     /     SWA 512     /     SEED 42',18,teal,700)
text(1386,53,f'已完成 {len(s)} / 8 组     ·     每组 3,815 步     ·     20 个验证点',18,sub,500,'end')
text(50,110,'不同 RoPE 频率与位置偏置的验证损失',39,ink,700)
if runs>1:
    caption=f'{best} 组从第 {steps[-runs]:,} 步起连续 {runs} 个验证点损失最低。末步复评为 {score[best]:.6f}，比 A 低 {score["A"]-score[best]:.6f}。'
else:caption=f'{best} 组末步复评损失最低，为 {score[best]:.6f}。'
text(52,151,caption,21,sub)
line(52,178,1388,178)
text(52,221,'训练全程',25,ink,700)
text(202,221,'Val loss  ·  nats / token，越低越好',17,sub)
text(838,221,'第 3,815 步复评',24,ink,700)
text(1385,221,'按损失从低到高排列',16,sub,400,'end')
plots=[]
def chart(key,left,right,top,btm,xmin,ylim,yt,xt,values):
    sx=lambda x:left+(x-xmin)*(right-left)/(3815-xmin)
    sy=lambda y:btm-(y-ylim[0])*(btm-top)/(ylim[1]-ylim[0])
    def fmt(x):return ('+' if x>0 else '')+str(x).replace('-','−')
    for y in yt:
        line(left,sy(y),right,sy(y),'#9bafbb' if y==0 else light,1.7 if y==0 else 1.05)
        text(left-15,sy(y)+6,fmt(y) if key=='b' else f'{y:.1f}',17,sub,400,'end')
    for x in xt:
        text(sx(x),btm+26,f'{x:,}',16,sub,400,'middle')
        line(sx(x),btm,sx(x),btm+5,'#9aabb5')
    if key=='t':text((left+right)/2,btm+58,'训练步数',17,sub,500,'middle')
    else:text((left+right)/2,btm+59,'训练步数',17,sub,500,'middle')
    take=[i for i,t in enumerate(steps) if t>=xmin]
    ends={}
    for m in [c for c in 'ABHGFCD' if c in s]+(['E'] if 'E' in s else []):
        add(f'<g class="trace" data-id="{m}">')
        xy=[(round(sx(steps[i]),2),round(sy(values[m][i]),2)) for i in take]
        pts=' '.join(f'{x},{y}' for x,y in xy)
        width=(3.5 if m==best else 2.35) if key=='b' else (2.9 if m==best else 2.2)
        add(f'<polyline points="{pts}" fill="none" stroke="{col[m]}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" stroke-dasharray="{style[m] or "none"}"/>')
        for k,(x,y) in enumerate(xy):
            if k==len(xy)-2:continue
            marker(x,y,m,(4.5 if m==best else 3.45) if key=='b' else 2.8)
        ends[m]=xy[-1][1]
        add('</g>')
    if key=='b':
        pos=top-6
        for m in sorted(s,key=ends.get):
            x=right;y=ends[m];pos=max(pos+25,y-18)
            if m=='A':pos=max(pos,y)
            add(f'<g data-id="{m}" class="trace">')
            add(f'<path d="M{x+6},{y} H{x+19} L{x+42},{pos} h13" fill="none" stroke="{col[m]}" stroke-width="1.5"/>')
            text(x+64,pos+6,m,18,col[m],700)
            dv=values[m][-1]
            text(1380,pos+6,'0.00' if m=='A' else f'{dv:+.2f}'.replace('-','−'),18,col[m],600,'end')
            add('</g>')
    plots.append([key,left,right,top,btm,xmin])
    add(f'<line id="cursor{key}" x1="0" y1="{top}" x2="0" y2="{btm}" stroke="#223e55" stroke-width="1.3" stroke-dasharray="4 4" opacity="0"/>')
    rect(left-5,top-5,right-left+10,btm-top+10,'transparent',ext=f'class="zone" id="zone{key}"')
chart('t',113,770,251,504,200,(1.93,3.46),[2,2.3,2.6,2.9,3.2,3.4],[200,800,1400,2000,2600,3200,3815],vals)
for x,txt,align in [(853,'组别','start'),(952,'旋转频率 i 与额外偏置','start'),(1241,'Val loss','end'),(1379,'相对 A','end')]:
    text(x,260,txt,16,sub,500,align)
line(836,273,1387,273)
for k,m in enumerate(order):
    y=279+k*(299/len(s))
    dy=299/len(s)
    cy=y+dy/2
    add(f'<g class="row trace" data-id="{m}"><title>点击突出显示 {m} 组。再次点击恢复所有曲线。</title>')
    rect(835,y,556,dy-1,'#e3f5ef' if k==0 else '#ffffff',5,'class="bg"')
    line(851,cy,894,cy,col[m],3,style[m]);marker(872.5,cy,m,4.3)
    text(906,cy+6,m,19,col[m],700)
    text(950,cy+6,design[m],16,ink,600 if k==0 else 400)
    text(1243,cy+6,f'{score[m]:.6f}',18,ink,700 if k==0 else 500,'end')
    text(1379,cy+6,'基准' if m=='A' else f'{score[m]-score["A"]:+.6f}'.replace('-','−'),17,teal if score[m]<score['A'] else sub,600 if k==0 else 400,'end')
    add('</g>')
line(52,594,1388,594)
text(52,638,'相对 A 组的损失差',25,ink,700)
text(306,638,'(Val loss − A) × 1,000     ·     从第 1,000 步起，负值表示优于 A',18,sub)
text(1381,638,'末步差值 × 1,000',16,sub,500,'end')
low=min(-14,math.floor(min(min(v[4:]) for v in diff.values())-1))
high=max(8,math.ceil(max(max(v[4:]) for v in diff.values())+1))
chart('b',113,1192,667,894,1000,(low,high),[x for x in range(-24,24,4) if low<=x<=high],[1000,1400,1800,2200,2600,3000,3400,3815],diff)
line(52,971,1388,971)
text(52,1005,'曲线取自训练日志，未平滑。表格取最终权重在 256 行验证集上的复评结果。C 组复用同配置的历史实验。',16,sub)
missing='、'.join(x for x in 'ABCDEFGH' if x not in s)
text(1386,1005,(missing+' 组尚未完成，未纳入') if missing else '8 组均已完成',16,teal,600,'end')
add('</svg>')
svg=''.join(o)
(r/'completed.svg').write_text(svg)
db=json.dumps(dict(steps=steps,order=order,vals=vals,diff=diff,plots=plots,colors=col))
html='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>0.1B SWA · 已完成组的验证曲线</title><meta name="viewport" content="width=device-width, initial-scale=1"><style>*{box-sizing:border-box}body{background:#ecf1f4;color:#21374b;margin:0;font:15px system-ui,sans-serif}main{max-width:1440px;background:white;margin:auto;position:relative}svg{display:block;width:100%;user-select:none}footer{padding:18px 3.6%;font-size:15px;background:#f5f8fa;line-height:1.7}button{cursor:pointer;border:1px solid #aec7cd;border-radius:5px;padding:6px 12px;background:white;color:#006c5b;font:inherit;margin-right:14px}#tip{position:fixed;z-index:8;background:white;border:1px solid #cedae0;border-radius:8px;box-shadow:0 4px 20px #122b401f;pointer-events:none;padding:12px;line-height:1.5;font-variant-numeric:tabular-nums;font-size:14px}td,th{padding:3px 7px;text-align:right}th{font-weight:500;color:#536779}</style><main>'''+svg+'''<footer><button id="reset">全部显示</button>点击右上表格的任意一行可以单独查看该组，再点一次恢复。把指针移到曲线上可比较同一步的各组数值。</footer><div id="tip" hidden></div></main><script>
const db='''+db+''';
const tip=document.querySelector('#tip'),svg=document.querySelector('svg');
let active='';
function select(id){active=id===active?'':id;for(let n of document.querySelectorAll('.trace')){n.classList.toggle('muted',!!active&&n.dataset.id!==active);n.classList.toggle('picked',n.dataset.id===active)}}
for(let n of document.querySelectorAll('.row'))n.onclick=()=>select(n.dataset.id);
document.querySelector('#reset').onclick=()=>select('');
for(let [key,x1,x2,y1,y2,x0] of db.plots){
let z=document.getElementById('zone'+key),c=document.getElementById('cursor'+key);
z.onpointerleave=()=>{tip.hidden=true;c.setAttribute('opacity',0)};
z.onpointermove=z.onpointerdown=e=>{
let p=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse()),step=x0+(3815-x0)*(p.x-x1)/(x2-x1);
let j=db.steps.reduce((a,b,i)=>Math.abs(b-step)<Math.abs(db.steps[a]-step)?i:a,0);
const X=x1+(db.steps[j]-x0)/(3815-x0)*(x2-x1);
c.setAttribute('x1',X);c.setAttribute('x2',X);c.setAttribute('opacity',.78);
let show=[...db.order].sort((a,b)=>db.vals[a][j]-db.vals[b][j]);
tip.innerHTML='<b>第 '+db.steps[j]+' 步</b><table><tr><th>组别</th><th>Val loss</th><th>相对 A</th></tr>'+show.map(m=>'<tr style="font-weight:'+(active===m||m===show[0]?700:400)+'"><td style="color:'+db.colors[m]+'">'+m+'</td><td>'+db.vals[m][j].toFixed(6)+'</td><td>'+(db.diff[m][j]>0?'+':'')+(db.diff[m][j]/1000).toFixed(6)+'</td></tr>').join('')+'</table>';
tip.hidden=false;
tip.style.left=Math.max(1,e.clientX+tip.offsetWidth+25>innerWidth?e.clientX-tip.offsetWidth-12:e.clientX+12)+'px';
tip.style.top=Math.max(1,Math.min(innerHeight-tip.offsetHeight-6,e.clientY-95))+'px';
};
}
</script></html>'''
(r/'completed.html').write_text(html)
