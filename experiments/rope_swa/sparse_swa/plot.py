"""Make the validation-loss figure from results.csv. Requires Pillow and macOS fonts.

python3 -B plot.py
python3 -B plot.py --input results.csv --output loss.png
"""
from __future__ import annotations

import argparse
import csv
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
DS = (128, 64, 32, 16, 8, 4, 2, 1)
FAMILIES = ('i7', 'i5678')
BASE = 'partial47172'
REFS = {BASE: 'Partial · 47172', 'baseline': '原始 Partial', 'swa16_nope': 'SWA16 + NoPE'}
INK, SUB, GRID, RULE = '#172f42', '#425c70', '#dae5ec', '#c9d7e1'
C = {'i7': '#006d61', 'i5678': '#58439b', 'reference': '#99501a'}
LABEL = {'i7': 'i = 7', 'i5678': 'i = 5, 6, 7, 8'}
S = 2
FACES = {'cn': ('Hiragino Sans GB.ttc', 0), 'title': ('Hiragino Sans GB.ttc', 2),
         'digit': ('Menlo.ttc', 0), 'bold': ('Menlo.ttc', 1)}


def load(path):
    by_key, refs = {}, {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        for entry in csv.DictReader(f):
            fam, mode = entry['family'], entry['mode']
            if fam not in C:
                raise ValueError(f'Unknown family {fam}')
            vals = {k: float(entry[k]) for k in ('val_loss','climbmix','megamath','swallowcode')}
            if not all(math.isfinite(v) and v >= 0 for v in vals.values()):
                raise ValueError(f'Invalid validation loss for {mode}')
            row = dict(mode=mode, family=fam, **vals)
            if fam == 'reference':
                if mode not in REFS or mode in refs:
                    raise ValueError(f'Unexpected or repeated reference {mode}')
                refs[mode] = row
            else:
                d = int(entry['d'])
                if (fam,d) in by_key or mode != f'{fam}_d{d}':
                    raise ValueError(f'Unexpected or repeated setting {mode}')
                by_key[fam,d] = dict(d=d, **row)
    expected = {(k,d) for k in FAMILIES for d in (DS if k == 'i7' else DS[:4])}
    if set(by_key) != expected or set(refs) != set(REFS):
        raise ValueError(f'Expected all 12 settings and 3 references. Missing {expected-set(by_key)}, {set(REFS)-set(refs)}')
    return by_key, refs


@lru_cache(maxsize=96)
def font(face,size):
    fname,idx = FACES[face]
    return ImageFont.truetype(str(Path('/System/Library/Fonts') / fname), size*S, index=idx)


def nice_ticks(values, n=5):
    lo,hi = min(values),max(values)
    span = max(hi-lo,1e-5)
    step0 = span / n
    power = 10 ** math.floor(math.log10(step0))
    step = next(m*power for m in (1,1.5,2,2.5,3,4,5,6,8,10) if m*power >= step0)
    a,b = math.floor(lo/step+1e-9), math.ceil(hi/step-1e-9)
    if a==b:
        a,b = a-1,b+1
    ticks = [i*step for i in range(a,b+1)]
    digits = max(0, -math.floor(math.log10(step)))
    while digits < 10 and abs(round(step,digits)-step) > step*1e-7:
        digits += 1
    return ticks[0]-step*.18,ticks[-1]+step*.18,ticks,digits


def signed(x):
    if abs(x)<.5e-6:
        return '0.000000'
    return f'{x:+.6f}'.replace('-', '−')


def render(src, out):
    data, refs = load(src)
    ref = refs[BASE]
    overall = lambda row: row['val_loss']
    ref_loss = overall(ref)
    ranked = sorted(data.values(),key=lambda row: (overall(row),row['family'],-row['d']))
    all_values = [overall(r) for r in ranked]
    # A separate detail view retains the lowest nine observations at least, and
    # never connects across hidden points. The main chart always shows everything.
    floor,ceiling = min(all_values+[ref_loss]),max(all_values+[ref_loss])
    cutoff = all_values[8]
    detail = ceiling-floor > 3.5 * max(cutoff-all_values[0],1e-6)
    zoom_max = all_values[0] + (ceiling-floor)/3.5
    width,height = 1820,1584
    img = Image.new('RGB',(width*S,height*S),'white')
    draw = ImageDraw.Draw(img)
    left,right = 45,width-45

    def xy(x,y): return (round(x*S),round(y*S))
    def txt(x,y,v,face='cn',size=21,col=INK,align='l',limit=0):
        v=str(v)
        while limit and font(face,size).getlength(v)>limit*S and size>13: size-=1
        ff=font(face,size)
        w=ff.getlength(v)
        px,py=xy(x,y)
        px=round(px-w*{'c':.5,'l':0,'r':1}[align])
        _,t,_,b=ff.getbbox(v)
        assert px>=0 and px+w<=width*S+1 and (not limit or w<=limit*S+1),v
        draw.text((px,round(py-(t+b)/2)),v,font=ff,fill=col)
    def rect(x,y,x1,y1,col):
        draw.rectangle([xy(x,y),xy(x1,y1)],fill=col)
    def line(x,y,x1,y1,col=RULE,lw=1):
        draw.line([xy(x,y),xy(x1,y1)],fill=col,width=max(1,round(S*lw)))
    def dash(x,y,x1,col):
        while x<x1:
            line(x,y,min(x+9,x1),y,col,2)
            x+=15
    def point(x,y,fam,r=6):
        if fam=='i7':
            draw.ellipse([xy(x-r,y-r),xy(x+r,y+r)],fill='white',outline=C[fam],width=round(S*3))
        else:
            q=r*1.22
            draw.polygon([xy(x-q,y),xy(x,y-q),xy(x+q,y),xy(x,y+q)],fill=C[fam])
    def title(x,y,number,label):
        txt(x,y,number,'bold',23,C['i7'])
        txt(x+49,y,label,'title',27)

    rect(left,17,width/2,23,C['i7'])
    rect(width/2,17,right,23,C['i5678'])
    txt(left,69,'0.1B  ·  SWA 层保留的旋转频率与验证损失','title',39)
    txt(right,69,'12 组实验    /    第 3,815 步    /    nats/token，越低越好','cn',22,SUB,'r')
    for x,k in zip([left,225],FAMILIES):
        line(x,130,x+40,130,C[k],3)
        point(x+20,130,k,7)
        txt(x+57,130,LABEL[k],'bold',21,C[k])
    dash(506,130,550,C['reference'])
    txt(567,130,f'Partial 47172    {ref_loss:.6f}','title',21,C['reference'])
    txt(right,130,'各层均无 ALiBi    /    第 4 层保留原有 16 对旋转维度','cn',21,SUB,'r')
    line(left,170,right,170)
    title(left,213,'01','不同分母下的总验证损失')
    txt(1050,213,'从左到右，旋转项的相对权重增大','cn',19,SUB,'r')
    line(1083,195,1083,627)

    def curves(x0,x1,zoom=False):
        y0,y1=270,529
        include=lambda v: not zoom or v<=zoom_max
        vals=[x for x in all_values+[ref_loss] if include(x)]
        lo,hi,ticks,digits=nice_ticks(vals)
        def X(j): return x0+(x1-x0)*j/7
        def Y(v): return y1-(v-lo)*(y1-y0)/(hi-lo)
        for j,d in enumerate(DS):
            line(X(j),y0,X(j),y1,GRID,.8)
            txt(X(j),566,f'√{d}','cn',19,INK,'c',68)
        for t in ticks:
            line(x0,Y(t),x1,Y(t),GRID)
            txt(x0-18,Y(t),f'{t:.{digits}f}','digit',19,SUB,'r',100)
        if include(ref_loss):
            dash(x0,Y(ref_loss),x1,C['reference'])
        for fam in FAMILIES:
            last=None
            for j,d in enumerate(DS):
                row=data.get((fam,d))
                if row and include(overall(row)):
                    p=X(j),Y(overall(row))
                    if last is not None: line(*last,*p,C[fam],3.3)
                    last=p
                else:
                    last=None
        for fam in FAMILIES:
            for j,d in enumerate(DS):
                row=data.get((fam,d))
                if row and include(overall(row)):
                    # Slightly larger rings keep coincident settings identifiable.
                    point(X(j),Y(overall(row)),fam,8.5 if fam=='i7' else 5.4)
        txt((x0+x1)/2,609,'保留的旋转项所用分母 √d','cn',20,SUB,'c')
    curves(169,1013)
    if detail:
        n=sum(v<=zoom_max for v in all_values)
        title(1115,213,'02','低损失区间放大')
        txt(right,213,f'显示 {n} / 12 个实验点','cn',19,SUB,'r')
        curves(1232,1737,True)
    else:
        title(1115,213,'02','相同分母的直接比较')
        txt(right,213,'4 对组损失减去 1 对组损失','cn',19,SUB,'r')
        diffs=[overall(data['i5678',d])-overall(data['i7',d]) for d in DS[:4]]
        span=max(abs(v) for v in diffs) or 1.
        x0,x1=1219,1604
        mid=(x0+x1)/2
        txt(x0,266,'4 对更低','title',19,C['i5678'])
        txt(x1,266,'1 对更低','title',19,C['i7'],'r')
        txt(mid,266,'0','digit',19,SUB,'c')
        for j,(d,v) in enumerate(zip(DS,diffs)):
            y=320+66*j
            txt(1193,y,f'√{d}','cn',21,INK,'r')
            line(x0,y,x1,y,GRID)
            val=mid+v/span*(x1-x0)*.5
            col=C['i5678'] if v<0 else C['i7'] if v>0 else SUB
            if v: rect(min(mid,val),y-9,max(mid,val),y+9,col)
            txt(right,y,signed(v),'bold',21,col,'r',159)
        line(mid,292,mid,546,INK,1.4)
        txt((1115+right)/2,609,'负值表示保留 4 对的损失较低，正值表示保留 1 对较低。','cn',20,SUB,'c',650)
    line(left,649,right,649)
    title(left,688,'03','总验证损失排名与分来源结果')
    txt(right,688,'Δ 为本行减去 Partial 47172，负值表示改善。名次按未舍入损失计算。','cn',21,SUB,'r')

    edges=[45,139,431,564,728,926,1124,1341,1558,1775]
    cols=('排名','SWA 旋转频率','分母','相对倍率','总验证损失','总损失 Δ','ClimbMix','MegaMath','SwallowCode')
    top,rh=727,47
    rect(left,top,right,top+rh,INK)
    for i,name in enumerate(cols):
        txt((edges[i]+edges[i+1])/2,top+rh/2,name,'title',20,'white','c')
    def rowtext(i,y,v,face='digit',size=22,col=INK,align='r'):
        x0,x1=edges[i],edges[i+1]
        x={'c':(x0+x1)/2,'r':x1-17,'l':x0+17}[align]
        txt(x,y,v,face,size,col,align,x1-x0-32)
    for j,r in enumerate(ranked+[refs[m] for m in REFS]):
        is_ref=j>=len(ranked)
        fam=r['family']
        y0=top+rh*(j+1)+(11 if is_ref else 0)
        y=y0+rh/2
        rank=1+sum(v<overall(r) for v in all_values)
        if is_ref:
            rect(left,y0,right,y0+rh,'#fbf4ec' if r['mode']==BASE else '#eef3f6')
            if j==len(ranked): line(left,y0,right,y0,RULE,2)
            rowtext(0,y,'—','cn',19,SUB,'c')
            rowtext(1,y,REFS[r['mode']],'title',21,C['reference'] if r['mode']==BASE else SUB,'c')
            for k in [2,3]: rowtext(k,y,'—','cn',19,SUB,'c')
        else:
            if rank==1:
                rect(left,y0,right,y0+rh,'#e3f4ef' if fam=='i7' else '#eee9f8')
                rect(left,y0,left+6,y0+rh,C[fam])
            elif j%2==1:
                rect(left,y0,right,y0+rh,'#f4f7fa')
            rowtext(0,y,rank,'bold',22,C[fam] if rank==1 else INK,'c')
            point(edges[1]+24,y,fam,6)
            txt(edges[1]+49,y,LABEL[fam],'bold',20,C[fam])
            rowtext(2,y,f'√{r["d"]}','cn',21,INK,'c')
            rowtext(3,y,f'{math.sqrt(128/r["d"]):.3f}×','digit',20,SUB)
        rowtext(4,y,f'{overall(r):.6f}','bold',23)
        diff=overall(r)-ref_loss
        rowtext(5,y,signed(diff),'bold' if not is_ref and rank==1 else 'digit',21,
                '#00685c' if diff<0 else '#99501a' if diff>0 else SUB)
        for k,s in enumerate(('climbmix','megamath','swallowcode'),6):
            rowtext(k,y,f'{r[s]:.6f}','digit',22)
        line(left,y0+rh,right,y0+rh,GRID,.9)
    txt(left,1526,'局部层仅调整保留的旋转项，相对倍率为 √(128/d)。其余维度全部转为 NoPE，内积仍除以 √128。','cn',20,SUB)
    txt(left,1561,'总验证损失按有效目标数加权。末三行为参考模型，不计入排名。每种设置仅训练一次。','cn',20,SUB)
    txt(right,1561,'损失值与差值均保留 6 位小数','cn',20,SUB,'r')
    out.parent.mkdir(exist_ok=True,parents=True)
    img.save(out,dpi=(192,192))
    print(out,img.size)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input',type=Path,default=ROOT/'results.csv')
    cli.add_argument('--output',type=Path,default=ROOT/'loss.png')
    args=cli.parse_args()
    render(args.input,args.output)
