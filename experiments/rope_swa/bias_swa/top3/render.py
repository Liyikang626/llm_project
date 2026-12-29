"""Render the six E/D/C comparison sheets and six sheets for each variant.

Run python3 -B render.py with Pillow and the standard macOS fonts. Read the
adjacent frequencies.csv and heads.csv from the matched measurements.
All displayed peaks and row bars are computed before rounding.
"""
import argparse
import csv
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
ORDER = 'EDC'
# Ink, header background, bar tint, legend.
PALETTE = {
    'E': ('#006450', '#dcf3ec', '#9adac6', '可学习 ALiBi'),
    'D': ('#604097', '#f0eafb', '#c4b5e9', '固定 ALiBi'),
    'C': ('#175f9c', '#e3f0fa', '#a5cff0', '固定 ALiBi'),
}
INK, SUB, SOFT, PAPER, ALT = '#172f43', '#4b6679', '#c4d4df', '#ffffff', '#f5f8fa'
FONT = {'cn': ('Hiragino Sans GB.ttc', 0), 'b': ('Hiragino Sans GB.ttc', 2),
        'n': ('Menlo.ttc', 0), 'nb': ('Menlo.ttc', 1),
        'sans': ('Avenir Next.ttc', 5), 'sb': ('Avenir Next.ttc', 2),
        'heavy': ('Avenir Next.ttc', 0)}


@lru_cache(None)
def font(face, size):
    path, idx = FONT[face]
    return ImageFont.truetype(str(Path('/System/Library/Fonts')/path), size=size, index=idx)


@lru_cache(None)
def baseline(face, size):
    f = font(face, size)
    p = f.getbbox('国' if face in {'cn','b'} else '0')
    return (p[1]+p[3])//2


def rows(f):
    with f.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def nfreq(m, l):
    return 16 if m=='D' or l==4 else 8


def number(x, maxlen, digits=5):
    if x is None:
        return 'NA'
    if x==0:
        return '0'
    # Prefer decimals, showing enough precision for both fast and slow planes.
    e = math.floor(math.log10(abs(x)))
    n = max(0, min(maxlen-max(1,e+1)-1, max(2,digits-e-1)))
    s = f'{x:.{n}f}'
    if len(s)>maxlen or float(s)==0:
        s = f'{x:.{maxlen-6}e}'
    return s


def opt(s):
    return None if s.strip().lower() in ('na','nan','','none') else float(s)


def validate(cond, msg):
    if not cond:
        raise ValueError(msg)


def load(inp):
    items, counts = {}, {}
    for a in rows(inp):
        m = a['model']
        l,h,kv,i,n = (int(a[k]) for k in ('layer','head','kv_head','i','n_pairs'))
        key=m,l,h,i
        validate(m in ORDER and 1<=l<=6 and 0<=h<12 and kv==h//3 and
                 0<=i<nfreq(m,l) and key not in items and counts.setdefault(l,n)==n and
                 n==(658159463 if l==4 else 195817384), f'Invalid record {key}')
        w=float(a['theta'])
        c=float(a['C'])
        z=opt(a['a'])
        r=opt(a['rho'])
        validate(math.isclose(w,1e5**(-i/16),rel_tol=1e-6) and
                 math.isfinite(c) and c>=0 and
                 ((z is None and c==0) or (z is not None and 0<z<=math.tau/w*1.000002)) and
                 ((r is None and c==0) or (r is not None and 0<=r<=1.000002)),
                 f'Invalid measurements {key}')
        if 'A' in a and 'B' in a:
            validate(math.isclose(math.hypot(float(a['A']),float(a['B'])),c,rel_tol=1e-6,abs_tol=1e-9),
                     f'Coefficient mismatch {key}')
        items[key]=w,c,z,r
    expected={(m,l,h,i) for m in ORDER for l in range(1,7)
              for h in range(12) for i in range(nfreq(m,l))}
    validate(items.keys()==expected,f'Missing records {sorted(expected-items.keys())[:3]}')
    return items,counts


def slopes(inp,data):
    result={}
    for a in rows(inp.parent/'heads.csv'):
        l,h,m=int(a['layer']),int(a['head']),a['model']
        key=m,l,h
        validate(key not in result and m in ORDER and 1<=l<=6 and 0<=h<12,
                 f'Invalid slope record {key}')
        n=nfreq(m,l)
        validate(int(a['n_freq'])==n and int(a['kv_head'])==h//3 and
                 int(a['peak_i'])==max(range(n),key=lambda i:data[m,l,h,i][1]),
                 f'Inconsistent head metadata {key}')
        val=opt(a['slope'])
        validate((l==4 and val is None) or (l!=4 and val is not None and
                 math.isfinite(val) and val>0), f'Unexpected slope {key}')
        result[key]=val
    validate(len(result)==216,'Expected one record for every variant, layer and query head')
    return result


def render(data, count, scale, l, models, dest):
    comp=len(models)==3
    full=l==4
    edge,gap=(54,31) if comp else (45,25)
    prefix=316 if comp else 330
    cw,aw,rw=(155,191,142) if comp else (190,231,167)
    group=cw+aw+rw
    panel=prefix+group*len(models)
    row_h,head_h,col_h=(43,62,49) if comp else (49,62,51)
    lines=max(nfreq(m,l) for m in models)
    panel_h=lines*row_h+head_h+col_h
    top=419 if comp else 364
    bottom=140 if comp else 142
    w=2*edge+3*panel+2*gap
    H=top+4*panel_h+3*gap+bottom
    right=w-edge
    im=Image.new('RGB',(w,H),PAPER)
    draw=ImageDraw.Draw(im)
    peaks={(m,h):max(range(nfreq(m,l)),key=lambda k:data[m,l,h,k][1])
           for m in models for h in range(12)}

    def txt(x,y,s,size=28,face='cn',c=INK,anchor='l',span=0):
        f=font(face,size)
        width=f.getlength(s)
        if span:
            validate(width<=span+1,f'Text overflow {s} (width {width} > {span})')
        left=round(x-(width if anchor=='r' else width*.5 if anchor=='c' else 0))
        validate(-1<=left and left+width<=w+1,f'Outside image {s}')
        draw.text((left,round(y)-baseline(face,size)),s,font=f,fill=c)
        return left+round(width)

    def box(x,y,width,height,c):
        if width>0 and height>0:
            draw.rectangle((x,y,x+width-1,y+height-1),fill=c)

    def hline(x,y,width,c=SOFT):
        draw.line((x,y,x+width-1,y),fill=c,width=2)

    for k,m in enumerate(models):
        a=int((right-edge)*k/len(models))
        b=int((right-edge)*(k+1)/len(models))
        box(a+edge,22,b-a,10,PALETTE[m][0])
    tag='0.1B     /     RoPE      ·      SEED 42      /      STEP 3,815'
    txt(edge,82 if comp else 75,tag,38 if comp else 29,'heavy',INK)
    txt(right,82 if comp else 75,f'32 行验证文本     ·     524,288 token     ·     每头 {count:,} 个可见位置对',
        35 if comp else 27,'cn',SUB,'r')
    kind='全局注意力' if full else '局部注意力'
    y=171 if comp else 146
    title=f'第 {l} 层    {kind}    /    RoPE 逐头测量'
    if not comp:
        title=f'{models} 组    /    第 {l} 层    {kind}'
    txt(edge,y,title,70 if comp else 60,'b')
    note='同文档全部因果可见位置     ·     本层不加 ALiBi' if full else '同文档因果可见位置     ·     SWA 最大距离 512'
    txt(right,y,note,40 if comp else 32,'cn',SUB,'r')
    # Each variant has one strip with a histogram of the 12 heads' maxima.
    for idx,m in enumerate(models):
        dark,bg,bar,name=PALETTE[m]
        x=edge+(panel+gap)*idx if comp else edge
        nw=panel if comp else right-edge
        y0=241 if comp else 204
        hgt=147 if comp else 134
        box(x,y0,nw,hgt,bg)
        box(x,y0,10,hgt,dark)
        hist=Counter(peaks[m,h] for h in range(12))
        F=nfreq(m,l)
        mname=f'{m} 组    {name}'
        if full:
            mname=f'{m} 组    局部层用{name}'
        txt(x+32,y0+42,mname,37 if comp else 35,'b',dark)
        txt(x+32,y0+99,f'{F} 个频率     ·     {hist[7]} / 12 个头主频为 i = 7',
            29,'cn',INK,span=632)
        start=x+(693 if comp else 770)
        txt(start,y0+42,'主频',24,'b',dark)
        txt(start,y0+102,'头数',24,'b',dark)
        size=(x+nw-26-start-69)/F
        for i in range(F):
            u=int(start+70+i*size)
            ft='nb' if hist[i]>0 else 'n'
            txt(u+size/2,y0+42,str(i),25,'n',SUB,'c')
            if hist[i]:
                box(u+3,y0+76,int(size)-6,52,dark if hist[i]==max(hist.values()) else bar)
            txt(u+size/2,y0+102,str(hist[i]),26,ft,
                PAPER if hist[i]==max(hist.values()) else dark if hist[i] else '#647c8b','c')

    for q in range(12):
        x=edge+(q%3)*(panel+gap)
        y=top+(q//3)*(panel_h+gap)
        box(x,y,prefix,head_h,INK)
        txt(x+prefix/2,y+head_h/2,f'Q{q:02d}  /  KV{q//3}',32,'nb',PAPER,'c')
        ycol=y+head_h
        first=ycol+col_h
        box(x,ycol,prefix,col_h,'#e5edf2')
        txt(x+39,ycol+col_h/2,'i',28,'nb',INK,'c')
        txt(x+prefix-18,ycol+col_h/2,'θᵢ',29,'nb',INK,'r')
        for i in range(lines):
            v=first+i*row_h
            box(x,v,prefix,row_h,'#edf3f7' if i%2==0 else '#e7eef3')
            txt(x+39,v+row_h/2,str(i),28 if comp else 30,'n',INK,'c')
            val=number(data[models[1] if comp else models[0],l,q,i][0],12,6)
            txt(x+prefix-18,v+row_h/2,val,27 if comp else 29,'n',SUB,'r',prefix-88)
        for j,m in enumerate(models):
            dark,bg,bar,_=PALETTE[m]
            u=x+prefix+j*group
            peak=peaks[m,q]
            active=nfreq(m,l)
            highest=data[m,l,q,peak][1]
            box(u,y,group,head_h,dark)
            txt(u+21,y+head_h/2,m,35,'heavy',PAPER)
            txt(u+81,y+head_h/2,f'主频  i = {peak}',26 if comp else 29,'b',PAPER)
            detail='无 ALiBi' if full else f's = {scale[m,l,q]:.6f}'
            txt(u+group-16,y+head_h/2,detail,25 if comp else 29,'cn' if full else 'n',PAPER,'r')
            box(u,ycol,group,col_h,bg)
            for a,s in [(cw,'Cᵢ'),(cw+aw,'aᵢ'),(group,'ρᵢ')]:
                txt(u+a-14,ycol+col_h/2,s,29 if comp else 31,'nb',dark,'r')
            for i in range(active):
                _,C,a,rho=data[m,l,q,i]
                v=first+i*row_h
                main=(i==peak)
                box(u,v,group,row_h,bg if main else PAPER if i%2==0 else ALT)
                if highest>0 and C>0:
                    wide=max(1,round((cw-10)*C/highest))
                    box(u+4,v+4,wide,row_h-8,bar)
                if main:
                    box(u,v,7,row_h,dark)
                ft='nb' if main else 'n'
                color=dark if main else INK
                vals=[(cw,cw,number(C,8,5)),(cw+aw,aw,number(a,10,6)),(group,rw,
                     'NA' if rho is None else f'{rho:.5f}')]
                for pos,span,num in vals:
                    txt(u+pos-12,v+row_h/2,num,28 if comp else 32,ft,color,'r',span-18)
            if active<lines:
                v=first+active*row_h; h2=(lines-active)*row_h
                box(u,v,group,h2,'#f1f5f7')
                txt(u+group/2,v+h2/2-35,'i = 8–15',31,'nb','#6b818d','c')
                txt(u+group/2,v+h2/2+25,'未旋转，归入 NoPE',27,'cn','#607785','c')
            box(u,ycol,2,panel_h-head_h,SOFT)
        if lines==16:
            hline(x,first+8*row_h,panel,'#b5c9d4')
        hline(x,y+panel_h,panel)
        box(x+panel-2,ycol,2,panel_h-head_h,SOFT)
    foot=H-bottom
    # Menlo covers Greek subscripts unavailable in Hiragino Sans GB.
    def inline(y,parts,size):
        cursor=edge
        for part in parts:
            face='nb' if isinstance(part,tuple) else 'cn'
            cursor=txt(cursor,y,part[0] if isinstance(part,tuple) else part,
                       size,face,INK if face=='nb' else SUB)+7
        validate(cursor<=right,'Legend overflow')
    inline(foot+47, [('θᵢ = 100000^(−i/16)',), '    ·    ', ('Cᵢ',), '为合成振幅，',
                     ('aᵢ',), '为最小正峰距（token），', ('ρᵢ',), '为相位一致性。',
                     '' if full else 's 为每个 token 的 ALiBi 惩罚斜率。'], 32 if comp else 25)
    inline(foot+101,['彩条按每个模型、每个头的最大', ('Cᵢ',),
                     '归一化。加粗行标出主频。不同头之间比较振幅请看数值。',
                     '本层各组均保留 16 对旋转。' if full else ''],30 if comp else 25)
    dest.parent.mkdir(parents=True,exist_ok=True)
    im.save(dest,compress_level=4,dpi=(300,300))
    print(dest,im.size,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'frequencies.csv')
    p.add_argument('--out',type=Path,default=ROOT/'figures')
    p.add_argument('--layer',type=int,choices=range(1,7))
    p.add_argument('--models',choices=['all','EDC','E','D','C'],default='all')
    args=p.parse_args()
    data,counts=load(args.input)
    scale=slopes(args.input,data)
    for l in [args.layer] if args.layer else range(1,7):
        for m in ([ORDER,*ORDER] if args.models=='all' else [args.models]):
            dest=args.out if len(m)>1 else args.out/m
            render(data,counts[l],scale,l,m,dest/f'layer_{l}.png')


if __name__=='__main__':
    main()
