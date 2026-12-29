"""Within-model and cross-model slope vs dominant-index plots, offline HTML."""
from analyse import *
from html import escape
r=read(here/'control.csv')
clr=['#19759b','#7556af','#00816c']
out=['''<!doctype html><html lang="zh"><meta charset="utf-8"><title>ALiBi 和主频的关系</title>
<style>body{margin:0;font-family:"Helvetica Neue","PingFang SC",sans-serif}svg{display:block;width:100%;font-variant-numeric:tabular-nums} circle:hover{stroke:#1b3142;stroke-width:3}text{pointer-events:none}</style>
<svg viewBox="0 0 1500 720" xmlns="http://www.w3.org/2000/svg"><rect width="1500" height="720" fill="white"/><rect width="1500" height="7" fill="#00816c"/>''']
def text(x,y,t,sz=20,col='#16334a',wt=450,pos='start'):
    out.append(f'<text x="{x}" y="{y}" font-size="{sz}" fill="{col}" font-weight="{wt}" text-anchor="{pos}">{escape(t)}</text>')
def line(x,y,a,b,color='#dce6eb'):
    out.append(f'<path d="M{x},{y}L{a},{b}" stroke="{color}" stroke-width="1.3"/>')
text(48,51,'0.1B    /    SWA 512    /    60 个局部头',19,'#007965',650)
text(48,105,'同一模型内，ALiBi 斜率大的头通常选择更高的旋转频率',36,wt=690)
text(48,146,'每个点表示一层中的一个头。纵轴为斜率 s（对数刻度），横轴为主频编号 i，越靠左角频率越高。',21,'#49677a')
for j,(field,sy,title) in enumerate([('A_peak_i','final','A 的主频 × E 的斜率'),('C_peak_i','initial','C 的主频 × C 的固定斜率'),('E_peak_i','final','E 的主频 × E 的学习斜率')]):
    x0=115+j*473; limit=8 if not j else 7
    n=sum(int(v[field])==7 for v in r)
    rho=corr([int(v[field]) for v in r],[float(v[sy]) for v in r])
    text(x0-40,212,title,24,clr[j],660)
    text(x0-40,248,'Spearman  '+f'{rho:+.3f}'.replace('-','−')+f'     ·     i = 7 有 {n} 个头',19)
    X=lambda x:x0+20+x*350/limit
    Y=lambda s:273+(math.log10(4)-math.log10(s))/(math.log10(4)-math.log10(.0002))*286
    for g in [3,1,.1,.01,.001,.0003]:
        y=Y(g);line(x0,y,x0+395,y)
        text(x0-8,y+6,str(g),16,'#476373',400,'end')
    for i in range(limit+1):
        x=X(i)
        text(x,591,str(i),18,'#425d72',500,'middle')
        pts=sorted([v for v in r if int(v[field])==i],key=lambda v:float(v[sy]))
        # Place close points side by side within each discrete category.
        plotted=[]
        for d in pts:
            v=float(d[sy]);y=Y(v)
            candidates=[0]+[a*k for k in range(1,7) for a in (-7,7)]
            dx=next((k for k in candidates if all((k-u)**2+(y-z)**2>=46 for u,z in plotted)),0)
            plotted.append((dx,y))
            label='L{} Q{:02d}     i = {}     s = {:.7f}'.format(d['layer'],int(d['head']),i,v)
            out.append(f'<circle cx="{x+dx}" cy="{y}" r="3.95" fill="{clr[j]}" stroke="white" stroke-width=".9"><title>{label}</title></circle>')
    line(x0,562,x0+395,562,'#a6bac4')
line(48,619,1452,619)
text(48,655,'左图按层号和头号匹配 A 与 E。中图和右图在同一模型内比较。A 可选 i = 0–15，其主频实际落在 0–8。',19,'#415d70')
text(48,689,'同一编号内的点做了水平错位以减少遮挡。C 和 E 都只旋转 i = 0–7，初始斜率相同。仅使用种子 42。',19,'#415d70')
out.append('</svg></html>')
(here/'relation.html').write_text(''.join(out))
