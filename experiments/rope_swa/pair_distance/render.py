"""Six layer charts and one extended global view per checkpoint, rendered from measured coefficients."""
from pathlib import Path
import json, math, argparse
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from prepare import P,D

S=2
W,H=2160,2226
ink,muted,grid,rule='#102D44','#50677A','#E1E9EF','#C2D1DB'
colors=('#096CA8','#CE5317')
accent='#006F62'
@lru_cache(None)
def font(s,f):
    face,ix={'cn':('Hiragino Sans GB.ttc',0),'head':('Hiragino Sans GB.ttc',2),
             'val':('Menlo.ttc',0),'bold':('Menlo.ttc',1)}[f]
    return ImageFont.truetype('/System/Library/Fonts/'+face,s*S,index=ix)
def pt(x,y):return round(x*S),round(y*S)
def rect(x,y,X,Y,c):p.rectangle([pt(x,y),pt(X,Y)],fill=c)
def text(x,y,t,size=18,c=ink,f='cn',anchor='lm'):
    p.text(pt(x,y),str(t),fill=c,font=font(size,f),anchor=anchor)
def line(x,y,X,Y,c=grid,w=1):
    p.line([pt(x,y),pt(X,Y)],fill=c,width=max(1,round(w*S)))
def mark(b,x,y,r=4,edge=False):
    for j in ([1.6,0] if edge else [0]):
        rr=r+j;c='white' if j else colors[b]
        if not b:p.ellipse([pt(x-rr,y-rr),pt(x+rr,y+rr)],fill=c)
        else:p.polygon([pt(x+rr*1.18*u,y+rr*1.18*v) for u,v in [(0,-1),(1,0),(0,1),(-1,0)]],fill=c)
def nice(v):
    v=max(v,1.e-6)
    e=10**math.floor(math.log10(max(v,1.e-6)))
    return next(c*e for c in (1,1.25,1.5,2,2.5,3,4,5,6,8,10) if c*e>=v-1.e-12)
def fmt(v):
    if abs(v)<.0001:return '0'
    if abs(v)>=1000:return f'{v/1000:g}k'
    return f'{v:.4g}'
def overview(model,l,y,global_full=False):
    global p
    layer=model['layers'][l-1]
    ids=layer['i']; F=len(ids)
    full=l==4
    n=16384 if global_full else 513
    y=y[:,:,:n]
    dots=np.asarray(layer['N'])
    c=np.array(layer['C']); a=np.array(layer['a'],float)
    im=Image.new('RGB',(W*S,H*S),'#F0F5F8')
    p=ImageDraw.Draw(im)
    rect(0,0,W,168,'white')
    rect(0,0,W,7,accent)
    text(35,40,'0.1B   /   '+model['label']+'    /    固定两对 token',22,accent,'head')
    text(35,90,f'第 {l} 层   ·   '+('全局注意力' if full else '滑动窗口注意力')+'   /   内积随距离的变化',36,ink,'head')
    text(35,139,'固定归一化后的 Q、K，扫描相对距离 x = m - n。纵轴为包含未旋转项 N 的原始内积。',20,muted)
    text(2118,39,f'0–{n-1:,} token     /     {F} 对旋转     /     {128-2*F} 维 NoPE',23,ink,'head','rm')
    for b,key in enumerate(('software','March')):
        yb=86+43*b
        mark(b,1390,yb,8)
        text(1415,yb,'P00'+str(1+b)+'    Q  engineers     K  '+key,23,colors[b],'bold')
        text(2118,yb,f'原文距离  {D[b]}',21,colors[b],'head','rm')
    def cell(h):
        left=22+(h%3)*709
        top=188+(h//3)*494
        width=696
        x0=left+75;x1=left+672; span=x1-x0
        rect(left,top,left+width,top+481,'white')
        rect(left,top,left+width,top+42,ink)
        text(left+15,top+21,f'Q{h:02d}  /  KV{h//3}',22,'white','bold')
        peaks=[str(z.argmax()) if np.ptp(z)>1e-10 else '—' for z in y[:,h]]
        text(left+width-15,top+21,'内积峰值距离    '+peaks[0]+'   /   '+peaks[1],18,'white','cn','rm')
        for b,xpos in enumerate([left+18,left+360]):
            mark(b,xpos+4,top+65,5)
            text(xpos+20,top+66,f'N {dots[b,h]:+.2f}   f({D[b]}) {y[b,h,D[b]]:+.2f}',17,colors[b],'bold')
        # Both traces share a linear scale within a head.
        ys=y[:,h];low=float(ys.min());high=float(ys.max())
        step=nice(max(1e-3,(high-low)/3.6))
        bot=math.floor(low/step)*step
        hi=math.ceil(high/step)*step
        if hi-bot<step*.9:hi+=step;bot-=step
        y0=top+93;y1=top+222
        def Y(v):return y1-(v-bot)/(hi-bot)*(y1-y0)
        def X(v):return x0+v/(n-1)*span
        for v in np.linspace(bot,hi,round((hi-bot)/step)+1):
            yy=Y(v)
            line(x0,yy,x1,yy,grid if abs(v)>1.e-7 else '#A7BCCB')
            text(x0-10,yy,fmt(v),15,muted,'val','rm')
        for k in ([0,4096,8192,12288,16383] if global_full else [0,128,256,384,512]):
            xx=X(k)
            line(xx,y0,xx,y1,grid,.7)
            text(xx,y1+17,k,15,muted,'val','mm')
        if not global_full:
            line(X(D[1]),y0,X(D[1]),y1,'#F2C2A9',1.1)
        for b,z in enumerate(ys):
            if global_full:
                # Show each physical pixel interval by its extrema and first real sample.
                buckets=np.linspace(0,n,round(span*S)+1,dtype=int)
                i=buckets[:-1]
                mn=np.minimum.reduceat(z,i);mx=np.maximum.reduceat(z,i)
                lighten=['#64A4C8','#E69168'][b]
                for j0,q,r in zip(i,mn,mx):line(X(j0),Y(q),X(j0),Y(r),lighten,.5)
                p.line([pt(X(j0),Y(z[j0])) for j0 in i],fill=colors[b],width=1)
            else:
                points=[pt(X(j0),Y(k)) for j0,k in enumerate(z)]
                p.line(points,fill=colors[b],width=round(1.7*S),joint='curve')
        for b in [1,0]:mark(b,X(D[b]),Y(ys[b,D[b]]),5,True)
        line(left+16,top+260,left+width-16,top+260,grid)
        if F==0:
            text(left+width/2,top+347,'全部 128 维均为 NoPE，内积恒为 N。',21,ink,'head','mm')
            text(left+width/2,top+388,'没有旋转频率，Cᵢ 和 aᵢ 不适用。',19,muted,'cn','mm')
            return
        dense=F==64
        # With gaps, retain the original index locations on the frequency axis.
        scale=64 if dense else 16
        dx=span/scale
        def xi(i):return x0+dx*(i+.5)
        if not dense:
            for i in range(16):
                if i not in ids:
                    rect(xi(i)-dx/2,top+277,xi(i)+dx/2,top+445,'#F4F6F8')
            if 7 in ids:rect(xi(7)-dx/2,top+277,xi(7)+dx/2,top+445,'#E1F4F0')
        ymax=nice(float(c[:,h].max()))
        text(left+12,top+309,'C',21,ink,'bold')
        text(left+25,top+314,'i',15,ink,'val')
        text(x0-8,top+278,fmt(ymax),15,muted,'val','rm')
        text(x0-8,top+346,'0',14,muted,'val','rm')
        for yv in (top+278,top+312,top+346):line(x0,yv,x1,yv,grid)
        bar=min(10,dx*.38)
        for j,i in enumerate(ids):
            for b in range(2):
                x=xi(i)+(b-.5)*bar*1.1
                height=c[b,h,j]/ymax*68
                rect(x-bar*.48,top+346-height,x+bar*.48,top+346,colors[b])
        if F==1:
            for b in range(2):
                text(x0+12,top+298+26*b,f'C(7) = {c[b,h,0]:.4f}',16,colors[b],'bold')
        text(left+12,top+392,'a',21,ink,'bold')
        text(left+25,top+397,'i',15,ink,'val')
        alo=min(-1,math.floor(math.log10(max(1.e-12,float(np.nanmin(a[:,h]))))))
        def YA(val):return top+442-(math.log10(val)-alo)/(6-alo)*76
        for value in (1,1e3,1e6):
            yy=YA(value)
            text(x0-8,yy,{1:'1',1e3:'1k',1e6:'1M'}[value],14,muted,'val','rm')
            line(x0,yy,x1,yy,grid,.9)
        for j,i in enumerate(ids):
            for b in range(2):
                val=a[b,h,j]
                if np.isfinite(val):
                    mark(b,xi(i)+(b-.5)*min(10,dx*.47),YA(val),2.2 if dense else 3.8)
        if F==1:
            for b in range(2):
                text(x0+12,top+390+23*b,f'a(7) = {a[b,h,0]:.4f}',16,colors[b],'bold')
        text(x0-10,top+461,'i',17,ink,'bold','rm')
        for j in (list(range(0,63,4))+[63] if dense else range(16)):
            text(xi(j),top+461,j,15,muted if j in ids else '#94A6B6','bold' if j in ids else 'val','mm')
    for h in range(12):cell(h)
    text(32,2180,'每头上图为未缩放内积，圆点与菱形标出真实距离。峰值距离按蓝、橙顺序列出。',19,muted)
    text(32,2210,'下图按原频率编号 i 排列。柱高为振幅 C(i)，散点为最小正峰位 a(i)（对数轴，单位为 token）。',19,muted)
    text(W-30,2180,'同一头两条曲线共用纵轴，不同头分别定标。',19,muted,'cn','rm')
    msg='全程显示每个像素区间内的极值范围。' if global_full else '完整内积不含 logit 缩放和 ALiBi 偏置。'
    text(W-30,2210,msg,19,accent,'cn','rm')
    return im
def render(models,mode,layer,wide):
    dest=P/'figures'/mode
    dest.mkdir(exist_ok=True,parents=True)
    with np.load(P/'scores.npz',allow_pickle=False) as z:
        y=z[f'{mode}_L{layer}']
    im=overview(models[mode],layer,y,wide)
    path=dest/(f'layer_{layer}'+('_global' if wide else '')+'.png')
    im.save(path,compress_level=3)
    print(path.name,mode,path.stat().st_size,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--models',nargs='+')
    ap.add_argument('--layers',nargs='+',type=int,default=list(range(1,7)))
    args=ap.parse_args()
    models=json.loads((P/'coefficients.json').read_text())
    for m in args.models or models.keys():
        for l in args.layers:
            render(models,m,l,False)
            if l==4:render(models,m,l,True)
