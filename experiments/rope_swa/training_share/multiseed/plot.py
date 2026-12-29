"""Plot cross-seed NoPE shares from layers.csv. Requires Pillow and macOS fonts."""
import argparse, csv, math
from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
PANELS = ('SWA', '1', '2', '3', '5', '6')
COLORS = {42:'#155c9c', 43:'#c45a09', 44:'#007961', 45:'#8a409f'}
INK, SUB, GRID, TEAL = '#182f42', '#425b6c', '#dce5ec', '#00695f'
EARLY = set(range(0,51,2))
HISTORY = {0,1,5,10,25,50,100,200,300,382,400,600,800,1200,1600,2000,2400,2800,3200,3600,3815}
SPECS = {
    'early': ('prefix', EARLY, range(0,51,10), '复跑的前 50 步，每 2 步测量，各图纵轴按实测范围放大'),
    'transition': ('prefix', EARLY | set(range(60,401,10)), range(0,401,50), '复跑的前 400 步，浅色区域为前 50 步，虚线标出第 382 步'),
    'late': ('historical', HISTORY, [0,400,1200,2000,2800,3815], '原训练轨迹，浅色区域为前 400 步，各图纵轴按实测范围放大'),
}


def read(root, tag):
    run, expected, _, _ = SPECS[tag]
    data = {l:{s:{} for s in COLORS} for l in PANELS}
    with (root/'layers.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            l = r['layer']
            if r['run'] != run or l not in PANELS: continue
            t,s,v = int(r['step']),int(r['seed']),float(r['nope_share'])
            if s not in COLORS or not 0 <= t <= max(expected) or (tag=='early' and t not in EARLY): continue
            if t in data[l][s] or not 0 <= v <= 1: raise ValueError(f'Invalid {run=} {l=} {s=} {t=}')
            data[l][s][t] = v*100
    for l in PANELS:
        for s,values in data[l].items():
            missing = expected-set(values)
            if missing or values.keys()!=data['SWA'][s].keys():
                raise ValueError(f'Check {tag=} {l=} {s=} steps, missing {sorted(missing)}')
    return data


@lru_cache(None)
def font(kind,size):
    file = 'Menlo.ttc' if kind in ('num','bold') else 'Hiragino Sans GB.ttc'
    return ImageFont.truetype(str(Path('/System/Library/Fonts')/file),size*2,index={'bold':1,'title':2}.get(kind,0))


def render(root,tag):
    data = read(root,tag)
    _,expected,xticks,desc = SPECS[tag]
    end,early = max(expected),tag=='early'
    w,h=2160,1500
    image=Image.new('RGB',(w*2,h*2),'white')
    draw=ImageDraw.Draw(image)
    def pt(x,y): return round(x*2),round(y*2)
    def box(x,y,r,b,c): draw.rectangle([pt(x,y),pt(r,b)],fill=c)
    def text(x,y,v,k='cn',n=21,c=INK,align='l',limit=None):
        v=str(v)
        f=font(k,n)
        length=f.getlength(v)
        xp=round(2*x-length*dict(l=0,r=1,m=.5)[align])
        _,t,_,b=f.getbbox(v)
        assert xp>=0 and xp+length<=w*2 and (not limit or length<=limit*2),v
        draw.text((xp,round(2*y-(t+b)*.5)),v,font=f,fill=c)
    def mark(s,x,y,r):
        col=COLORS[s]
        if s==42: draw.ellipse([pt(x-r,y-r),pt(x+r,y+r)],fill=col)
        elif s==43: draw.polygon([pt(x,y-1.36*r),pt(x+r*1.17,y+r),pt(x-r*1.17,y+r)],fill=col)
        elif s==44: box(x-r*.87,y-r*.87,x+r*.87,y+r*.87,col)
        else: draw.polygon([pt(x+u*r*1.3,y+v*r*1.3) for u,v in ((1,0),(0,1),(-1,0),(0,-1))],fill=col)

    box(40,17,w-40,23,TEAL)
    text(40,69,f'0.1B Partial RoPE  ·  NoPE 绝对贡献份额    /    训练第 0–{end} 步','title',39)
    for i,s in enumerate(COLORS):
        x=1430+i*178
        box(x,68,x+40,71,COLORS[s]); mark(s,x+20,69,8)
        text(x+53,69,f'seed {s}','bold',23,COLORS[s])
    counts=sorted({len(a) for a in data['SWA'].values()})
    ns=str(counts[0]) if len(counts)==1 else f'{counts[0]}–{counts[-1]}'
    text(40,123,f'{desc}    /    每个 seed 有 {ns} 个观测点','cn',24,SUB)
    text(w-40,123,'横轴为训练步数    /    5 个局部层，每层 12 个查询头','cn',23,SUB,'r')
    box(40,164,w-40,166,GRID)
    box(w/2,186,w/2+1,1372,GRID)
    limit=max(v for a in data.values() for series in a.values() for v in series.values())
    for idx,(layer,group) in enumerate(data.items()):
        x,y=40+idx%2*1062,207+idx//2*404
        text(x,y,'SWA 汇总' if idx==0 else f'第 {layer} 层','title',29,TEAL if not idx else INK)
        ending=[a[end] for a in group.values()]
        text(x+1016,y,f'第 {end} 步的种子间极差    {max(ending)-min(ending):.2f} 个百分点','cn',20,SUB,'r')
        left,right,top,bottom=x+80,x+622,y+53,y+321
        if tag!='transition':
            vals=[v for a in group.values() for v in a.values()]
            tick=next(k for k in (.1,.2,.5,1,1.5,2,2.5,3,4,5,10,15,20) if 6*k>=max(vals)-min(vals))
            lo=max(0,math.floor(min(vals)/tick-.12)*tick)
            hi=min(100,math.ceil(max(vals)/tick+.12)*tick)
        else:
            lo,hi,tick=0,min(100,max(80,math.ceil((limit+1)/10)*10)),10
        X=lambda t:left+(right-left)*t/end
        Y=lambda v:bottom-(bottom-top)*(v-lo)/(hi-lo)
        if not early: box(left,top,X(50 if end==400 else 400),bottom,'#eef7f5')
        for i in range(round((hi-lo)/tick)+1):
            v=lo+i*tick
            box(left,Y(v),right,Y(v)+.7,GRID)
            text(left-11,Y(v),f'{v:g}%','num',19,SUB,'r',69)
        for t in xticks:
            box(X(t),top,X(t)+.6,bottom,GRID)
            text(X(t),bottom+26,t,'num',18,SUB,'m')
        if end==400:
            for a in range(top,bottom,12): box(X(382),a,X(382)+1.2,min(a+6,bottom),'#8496a4')
        for s,series in group.items():
            points=[pt(X(t),Y(v)) for t,v in sorted(series.items())]
            draw.line(points,fill=COLORS[s],width=5,joint='curve')
        tablex=x+664
        box(tablex,top,x+1016,top+49,'#e8f0f5')
        for dx,label in [(40,'seed'),(133,'最高值' if early else '最低值'),(216,'所在步'),(303,f'{end} 步')]:
            text(tablex+dx,top+24,label,'title',19,INK,'m')
        for i,(s,series) in enumerate(group.items()):
            for j,(t,v) in enumerate(sorted(series.items())):
                mark(s,X(t),Y(v),5.0 if j%4==i else 2.5)
            step=(max if early else min)(sorted(series),key=series.get)
            cy=top+76+55*i
            if i%2==1: box(tablex,cy-27,x+1016,cy+27,'#f4f7f9')
            mark(s,tablex+18,cy,6.8)
            text(tablex+34,cy,s,'bold',21,COLORS[s])
            text(tablex+172,cy,f'{series[step]:.2f}%','num',20,INK,'r')
            text(tablex+216,cy,step,'num',19,SUB,'m')
            text(tablex+342,cy,f'{series[end]:.2f}%','bold',20,COLORS[s],'r')
        if idx<4: box(x,y+377,x+1018,y+378,GRID)
    box(40,1391,w-40,1393,GRID)
    text(40,1422,'NoPE 份额 = Σ|未旋转内积| / (Σ|未旋转内积| + Σ|旋转内积|)。SWA 汇总先对 5 层的 60 个查询头和所有可见位置对累加，再求比值。第 4 层为全局注意力，未计入。','cn',21,SUB)
    text(40,1466,'实线连接同一 seed 的相邻实测点，不做平滑。不同形状的标记交错放大。右表给出实测极值、首次出现的步数和终点份额。极差为四个终点份额的最大值减去最小值。','cn',21,SUB)
    image.save(root/f'{tag}.png',dpi=(192,192))
    print(root/f'{tag}.png',image.size)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--only',choices=SPECS)
    opts=p.parse_args()
    for fig in [opts.only] if opts.only else SPECS: render(opts.root,fig)
