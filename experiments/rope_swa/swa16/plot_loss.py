#!/usr/bin/env python3
"""Training trajectories and paired validation loss differences by source.

python3 plot_loss.py                         # metrics/*.csv -> figures/val_loss.png
python3 plot_loss.py --metrics DIR --output FIGURE.png

Requires Pillow and the local macOS fonts used for render.py. The top panels
use the curves logged during training. All bottom rows and confidence limits
come from the common checkpoint reevaluation, without refitting or smoothing.
"""
from __future__ import annotations

import argparse
import csv
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
B, P, N, A = 'baseline', 'partial', 'swa16_nope', 'swa16_alibi'
MODELS = (B, P, N, A)
SOURCES = ('all', 'climbmix', 'megamath-web-pro', 'swallowcode-v2')
SOURCE_NAMES = dict(zip(SOURCES, ('全部来源', 'ClimbMix', 'MegaMath-Web-Pro', 'SwallowCode-v2')))
COLOR = {B:'#80501d', P:'#654594', N:'#006b61', A:'#354f9a'}
LABEL = {B:'原始 Partial', P:'配套 Partial', N:'SWA16 + NoPE', A:'SWA16 + ALiBi'}
INK, SUB, RULE, GRID = '#182f42', '#455f72', '#cbd9e2', '#dce5eb'
SCALE = 2
FONT_ROOT = Path('/System/Library/Fonts')
FONTS = {'cn': ('Hiragino Sans GB.ttc', 0), 'bold': ('Hiragino Sans GB.ttc', 2),
         'mono': ('Menlo.ttc', 0), 'strong': ('Menlo.ttc', 1),
         'latin': ('Avenir Next.ttc', 2), 'heavy': ('Avenir Next.ttc', 0)}


def read_table(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def load(folder):
    curves = sorted(read_table(folder/'curves.csv'), key=lambda r: int(r['step']))
    steps = [int(r['step']) for r in curves]
    series = {m:[float(r[m]) for r in curves] for m in MODELS}
    if len(steps) != 20 or len(set(steps)) != 20 or not all(math.isfinite(x) for values in series.values() for x in values):
        raise ValueError('Expected 20 finite measurements on distinct steps for each model')
    summary, contrasts = {}, {}
    for row in read_table(folder/'val_loss.csv'):
        s = row['source']
        if s in summary:
            raise ValueError('Duplicate validation source '+s)
        summary[s] = {m:float(row[m]) for m in MODELS}
        summary[s].update(rows=int(row['rows']), tokens=int(row['valid_tokens']))
    for row in read_table(folder/'deltas.csv'):
        if row['reference'] != P or row['model'] not in (N,A):
            continue
        s,m = row['source'],row['model']
        values = tuple(float(row[k]) for k in ('delta','ci_lo','ci_hi'))
        d,lo,hi = values
        won,count = int(row['better_rows']),int(row['rows'])
        if (s,m) in contrasts or not all(map(math.isfinite,values)) or lo>hi or not 0<=won<=count:
            raise ValueError('Invalid paired contrast '+str((s,m)))
        if count!=summary[s]['rows'] or not math.isclose(d,summary[s][m]-summary[s][P],abs_tol=2e-6):
            raise ValueError('Difference or denominator inconsistent for '+str((s,m)))
        contrasts[s,m] = d,lo,hi,won,count
    if set(summary)!=set(SOURCES) or len(contrasts)!=8 or any(not math.isfinite(summary[s][m]) for s in SOURCES for m in MODELS):
        raise ValueError('Expected every model and all four source rows')
    for key in ('tokens','rows'):
        if summary['all'][key]!=sum(summary[s][key] for s in SOURCES[1:]):
            raise ValueError('Inconsistent combined '+key)
    return steps,series,summary,contrasts


def tick_scale(values, *, with_zero=False, target=5):
    """Nice linear bounds including every observation and the null if requested."""
    low,high = min(values),max(values)
    if with_zero:
        low,high = min(0.,low),max(0.,high)
    span = high-low or max(abs(high)*.1,1e-5)
    raw = span/target
    unit = 10**math.floor(math.log10(raw))
    step = next(m*unit for m in (1,1.5,2,2.5,3,4,5,6,8,10) if m*unit>=raw)
    a,b = math.floor(low/step+1e-10),math.ceil(high/step-1e-10)
    if b==a:
        a-=1
        b+=1
    ticks = [i*step for i in range(a,b+1)]
    return min(low,a*step)-span*.05, max(high,b*step)+span*.05, ticks


def signed(value, decimals=6):
    if abs(value) < .5 * 10**(-decimals):
        return '0.'+'0'*decimals
    return f'{value:+.{decimals}f}'.replace('-','−')


def labels_for(ticks, signed_axis=True):
    decimals = 1
    while decimals<10 and any(abs(v - round(v,decimals))>1e-10 for v in ticks):
        decimals+=1
    return [('0' if v==0 else signed(v,decimals)) if signed_axis else f'{v:.{decimals}f}' for v in ticks]


@lru_cache(maxsize=128)
def font(face, size):
    filename,index=FONTS[face]
    return ImageFont.truetype(str(FONT_ROOT/filename),size* SCALE,index=index)


def render(folder, output):
    steps,series,summary,contrasts = load(folder)
    width,height = 1820,1238
    img = Image.new('RGB',(width*SCALE,height*SCALE),'white')
    draw = ImageDraw.Draw(img)
    def xy(x,y):
        return round(x*SCALE),round(y*SCALE)
    def rect(x,y,right,bottom,color):
        draw.rectangle([xy(x,y),xy(right,bottom)],fill=color)
    def rule(x,y,x2,y2,color=RULE,lw=1):
        draw.line([xy(x,y),xy(x2,y2)],fill=color,width=max(1,round(SCALE*lw)))
    def dash(x,y,right,color):
        while x<right:
            rule(x,y,min(x+6,right),y,color,1.4)
            x+=11
    def text(x,y,value,face='cn',size=21,color=INK,align='l',maxwidth=None):
        value=str(value)
        f=font(face,size)
        while maxwidth is not None and f.getlength(value)>maxwidth*SCALE and size>13:
            size-=1
            f=font(face,size)
        length=f.getlength(value)
        px,py=xy(x,y)
        if align=='c': px-=length*.5
        if align=='r': px-=length
        _,top,_,bottom=f.getbbox('国' if face in ('cn','bold') else '0')
        draw.text((round(px),round(py-(top+bottom)*.5)),value,font=f,fill=color)
    def marker(m,cx,cy,r=4):
        color=COLOR[m]
        if m==A:
            draw.polygon([xy(cx-r*1.25,cy),xy(cx,cy-r*1.25),xy(cx+r*1.25,cy),xy(cx,cy+r*1.25)],fill=color)
        elif m==B:
            rect(cx-r*.85,cy-r*.85,cx+r*.85,cy+r*.85,color)
        elif m==P:
            draw.polygon([xy(cx-r,cy+r*.8),xy(cx,cy-r*1.2),xy(cx+r,cy+r*.8)],fill=color)
        else:
            draw.ellipse([xy(cx-r,cy-r),xy(cx+r,cy+r)],fill=color)
    def section(x,y,num,title):
        text(x,y,num,'strong',23,COLOR[N])
        text(x+48,y,title,'bold',27)
    left,right=56,width-56
    rect(left,21,width/2,28,COLOR[N])
    rect(width/2,21,right,28,COLOR[A])
    text(left,80,'SWA 层保留 8 个旋转频率后的验证损失','bold',43)
    text(right,80,f'0.1B   /   {steps[-1]:,} 步   /   {summary["all"]["rows"]:,} 行验证数据   /   {summary["all"]["tokens"]:,} 个有效目标','cn',22,SUB,'r')
    for x,m in zip((left,315,570,855),MODELS):
        rule(x,143,x+45,143,COLOR[m],2.3)
        marker(m,x+22.5,143,6)
        text(x+60,143,LABEL[m],'bold' if m in (B,P) else 'heavy',22,COLOR[m])
    text(right,143,'Δ = 方案损失 - 配套 Partial 损失    ｜    Δ < 0 表示改善','bold',22,INK,'r')
    rule(left,179,right,179)
    section(left,219,'01','训练期间的验证损失')
    text(372,221,'nats / token','latin',19,SUB)
    section(930,219,'02','两组实验与配套 Partial 的差值')
    text(861,221,f'每组 {len(steps)} 次验证，标记交错显示','cn',19,SUB,'r')
    text(right,221,'放大第 800 步至终点','cn',19,SUB,'r')
    def chart(x0,x1,values,is_delta=False):
        y0,y1=267,506
        start = steps.index(800) if is_delta else 0
        shown = steps[start:]
        values = {k:v[start:] for k,v in values.items()}
        lo,hi,ticks=tick_scale([v for vs in values.values() for v in vs],with_zero=is_delta,target=5)
        def X(t): return x0+(x1-x0)*(t-shown[0])/(shown[-1]-shown[0])
        def Y(v): return y1-(y1-y0)*(v-lo)/(hi-lo)
        tick_labels=labels_for(ticks,is_delta)
        for t,lab in zip(ticks,tick_labels):
            if is_delta and t==0:
                dash(x0,Y(t),x1,COLOR[P])
            else:
                rule(x0,Y(t),x1,Y(t),GRID)
            text(x0-13,Y(t),lab,'mono',18,COLOR[P] if is_delta and t==0 else SUB,'r',103 if is_delta else 65)
        # Display actual updates on a linear scale, including the short final interval.
        st=([800,1600,2400,3200,3815] if is_delta else [steps[0],steps[4],steps[9],steps[14],steps[-1]])
        for t in st:
            text(X(t),535,f'{t:,}','mono',18,SUB,'c')
        text((x0+x1)/2,570,'训练步数','cn',18,SUB,'c')
        for m,vs in values.items():
            pts = [(X(t),Y(v)) for t,v in zip(shown,vs)]
            draw.line([xy(*p) for p in pts],fill=COLOR[m],width=4 if not is_delta else 5,joint='curve')
        for j,(m,vs) in enumerate(values.items()):
            for i,(t,v) in enumerate(zip(shown,vs)):
                # Stagger markers on the almost coincident absolute trajectories.
                if is_delta or i%4==j:
                    marker(m,X(t),Y(v),4.6 if is_delta else 5)
    chart(128,840,series)
    chart(1052,1735,{m:[v-p for v,p in zip(series[m],series[P])] for m in (N,A)},True)
    rule(902,208,902,573)
    rule(left,606,right,606)
    section(left,649,'03','最终检查点在同一验证集上的复测')
    text(right,650,'点为损失差，横线为 95% 置信区间。按来源分层，对同一批验证行配对重采样 10,000 次。','cn',20,SUB,'r')

    all_intervals = [v for row in contrasts.values() for v in row[:3]]
    lo,hi,ticks = tick_scale(all_intervals,with_zero=True,target=3)
    f0,f1 = 949,1311
    def Fx(x): return f0+(x-lo)*(f1-f0)/(hi-lo)
    group_top,rowh = 740,103
    end=group_top+rowh*4
    rect(left,690,right,group_top,'#eaf0f5')
    for x,s in [(left+13,'数据来源'),(569,'方案')]:
        text(x,715,s,'bold',19,SUB)
    for x,s in [(334,'原始 Partial'),(501,'配套 Partial'),(768,'验证损失'),(917,'Δ'),(1738,'改善行数')]:
        text(x,715,s,'bold',19,SUB,'r')
    text(1130,715,'相对配套 Partial 的损失差','bold',19,SUB,'c')
    text(1478,715,'95% 置信区间','bold',19,SUB,'c')
    for ix,s in enumerate(SOURCES):
        sy=group_top+ix*rowh
        if ix==0: rect(left,sy,right,sy+rowh,'#f0f8f7')
        if ix==2: rect(left,sy,right,sy+rowh,'#f6f8fa')
        rule(left,sy,right,sy,RULE,1.35 if ix==1 else .8)
        if s=='megamath-web-pro':
            text(left+13,sy+rowh/2-13,'MegaMath','heavy',20,INK)
            text(left+13,sy+rowh/2+13,'Web-Pro','latin',19,SUB)
        else:
            text(left+13,sy+rowh/2,SOURCE_NAMES[s],'bold' if ix==0 else 'heavy',21,INK,'l',145)
        for m,x in [(B,334),(P,501)]:
            text(x,sy+rowh/2,f'{summary[s][m]:.6f}','strong' if ix==0 else 'mono',21,COLOR[m],'r')
        for x in ticks:
            if x!=0:
                rule(Fx(x),sy,Fx(x),sy+rowh,GRID,.9)
        rule(Fx(0),sy,Fx(0),sy+rowh,COLOR[P],1.5)
        for j,m in enumerate((N,A)):
            y=sy+rowh*(.27+.46*j)
            d,low,high,better,count=contrasts[s,m]
            color=COLOR[m]
            marker(m,552,y,5.5)
            text(568,y,'NoPE' if m==N else 'ALiBi','heavy',20,color)
            face='strong' if ix==0 else 'mono'
            text(768,y,f'{summary[s][m]:.6f}',face,21,INK,'r',121)
            text(917,y,signed(d),face,21,color,'r',132)
            rule(Fx(low),y,Fx(high),y,color,2.6)
            for bound in (low,high):
                rule(Fx(bound),y-6,Fx(bound),y+6,color,1.8)
            marker(m,Fx(d),y,6.4)
            text(1478,y,f'[{signed(low)}, {signed(high)}]',face,20,INK,'c',292)
            text(1738,y,f'{better} / {count}',face,20,SUB,'r',110)
    rule(left,end,right,end)
    labs=labels_for(ticks)
    span=Fx(ticks[1])-Fx(ticks[0])
    for x,lab in zip(ticks,labs):
        text(Fx(x),end+22,lab,'mono',17,COLOR[P] if x==0 else SUB,'c',span-5)
    text(left,end+60,'各来源的损失按有效目标数加权。改善行数统计方案损失低于配套 Partial 的行数。置信区间反映验证行抽样的不确定性，未计入不同训练种子的波动。','cn',19,SUB,'l',right-left)
    output.parent.mkdir(exist_ok=True,parents=True)
    img.save(output,format='PNG',dpi=(210,210))
    print(f'{output} {img.width} × {img.height}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics',type=Path,default=ROOT/'metrics')
    parser.add_argument('--output',type=Path,default=ROOT/'figures'/'val_loss.png')
    args=parser.parse_args()
    render(args.metrics,args.output)
