from html import escape
from pathlib import Path
import math
import numpy as np

P=Path(__file__).resolve().parent
CSS="""
@page{size:A4;margin:0}*{box-sizing:border-box}
body{margin:0;background:#e9eef2;color:#162e42;font:14.5px/1.62 "PingFang SC","Hiragino Sans GB",sans-serif;font-variant-numeric:tabular-nums;-webkit-print-color-adjust:exact;print-color-adjust:exact}
.page{position:relative;width:210mm;height:296.8mm;background:white;margin:20px auto;padding:12mm 14mm 16mm;break-after:page}
.p2 td,.p2 th,.p3 td,.p3 th,.p4 td,.p4 th{padding:4px 6px}.p3 p,.p4 p{line-height:1.49;margin:6px 0}.p3 .call,.p4 .call{line-height:1.5;margin:6px 0;padding:8px 12px}.page:last-child{break-after:auto}
@media print{body{background:white}.page{margin:0}}
header,footer{display:flex;justify-content:space-between;align-items:center;color:#006b62;font-weight:600}
header{font-size:13px;padding:9px 0 3px;letter-spacing:1px;border-top:4px solid #00786d}
footer{position:absolute;left:14mm;right:14mm;bottom:8mm;font-size:12px;border-top:1px solid #b6cace;color:#536979;padding-top:6px}
h1{font-size:28px;line-height:1.3;letter-spacing:-.6px;margin:14px 0 10px}
h2{font-size:17px;line-height:1.4;margin:15px 0 6px}
h3{font-size:15px;color:#006e65;margin:10px 0 4px}
p{margin:7px 0}strong{font-weight:600}b{font-weight:600;color:#00685e}
sub,sup{line-height:0}em{font-style:normal;color:#ac470e;font-weight:600}
small{font-size:12.3px;line-height:1.55;color:#465e70;display:block;margin:6px 0 9px}
.lead{font-size:15px;color:#29475a}
.call{margin:10px 0;padding:10px 13px;border-left:3px solid #078277;background:#ecf6f3}
.formula{background:#f0f4f7;text-align:center;font:17px/1.45 "Times New Roman",sans-serif;padding:9px;margin:7px 0}
table{font-size:13px;border-collapse:collapse;width:100%;margin:8px 0 6px;line-height:1.35}
td,th{padding:5px 6px;text-align:right;white-space:nowrap;border-bottom:1px solid #dbe4e8}
th:first-child,td:first-child{text-align:left}th{background:#1f3a50;color:#fff;font-weight:500}
td:first-child{font-weight:600}tr:nth-child(even){background:#f4f7f9}
table .focus{background:#dcf3ed;color:#005f54;font-weight:600}
.tight table{font-size:12.5px}.tight td,.tight th{padding:4px 5px}
svg{display:block;width:100%;height:auto}svg text{font-family:"PingFang SC",sans-serif;fill:#435e70;font-size:12px}
.twocol{display:grid;grid-template-columns:1fr 1fr;gap:16px}
"""
def page(n,topic,title,body):
    return f'<article class="page p{n}"><header><span>0.8B　/　Partial RoPE　·　第 2 层高频头</span><span>{topic}</span></header><h1>{title}</h1>'+body+f'<footer><span>Assignment 3　 /　20 层　·　24 个查询头　·　4 个 KV 头</span><span>{n:02d}　 /　03</span></footer></article>'
def table(cols,rows,highlight=()):
    out='<table><tr>'+''.join('<th>'+str(s)+'</th>' for s in cols)+'</tr>'
    for j,row in enumerate(rows):
        assert len(row)==len(cols)
        out+=('<tr class="focus">' if j in highlight else '<tr>')+''.join('<td>'+str(s)+'</td>' for s in row)+'</tr>'
    return out+'</table>'
def chart(series,cap,ticks,percent=False,height=222,zero=True,leg=170):
    w=680;x0=49;y0=38;y1=height-29;x1=660
    data=np.array([x[1][:cap+1] for x in series])*(100 if percent else 1)
    mn=min(0,data.min()) if zero else data.min()
    mx=data.max()
    raw=(mx-mn)/4
    fac=10**math.floor(math.log10(raw))
    step=min(x*fac for x in [1,1.5,2,2.5,3,4,5,6,8,10,12] if x*fac>=raw)
    mn=math.floor(mn/step)*step;mx=math.ceil(mx/step)*step
    X=lambda x:x0+x*(x1-x0)/cap
    Y=lambda y:y1-(y-mn)*(y1-y0)/(mx-mn)
    parts=[f'<svg viewBox="0 0 {w} {height}" xmlns="http://www.w3.org/2000/svg">']
    for i in ticks:
        parts.append(f'<path d="M{X(i)} {y0}V{y1}" stroke="#eef2f4"/><text x="{X(i)}" y="{y1+17}" text-anchor="middle">{i}</text>')
    for v in np.arange(mn,mx+.1*step,step):
        if abs(v)<1.e-9:v=0.
        color='#a2b5c3' if v==0 else '#d9e3ea'
        parts.append(f'<path d="M{x0} {Y(v)}H{x1}" stroke="{color}"/><text x="{x0-8}" y="{Y(v)+4}" text-anchor="end">{v:g}{"%" if percent else ""}</text>')
    for j,(label,arr) in enumerate(series):
        col=['#00796d','#bf521a','#4b69b5','#915da7'][j];left=27+leg*j
        parts.append(f'<path d="M{left} 17h20" stroke="{col}" stroke-width="3"/><text x="{left+25}" y="21" style="fill:{col};font-weight:600">{label}</text>')
        pts=" ".join(f"{X(i):.2f},{Y(v):.2f}" for i,v in enumerate(data[j]))
        parts.append(f'<polyline points="{pts}" stroke="{col}" fill="none" stroke-width="2.1" stroke-linejoin="round"/>')
        if cap<=32:
            parts.extend(f'<circle cx="{X(i)}" cy="{Y(v)}" r="2.6" fill="{col}"/>' for i,v in enumerate(data[j]))
    return ''.join(parts)+'</svg>'
