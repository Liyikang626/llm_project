"""Reproduce KV3's pooled RoPE score curves using only data/rope.csv.

On macOS run python3 -B waves.py. Curves join integer distances and do not
include NoPE or query-wise softmax. Peak markers refer to this integer grid.
"""
from __future__ import annotations

import csv
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
HEADS = range(18,24)
D = range(513)
INK, SUB, RULE = '#162f43', '#415c70', '#d6e1e9'
TEAL, BLUE, ORANGE = '#006e62', '#315e9b', '#bd5319'
MINT, SKY, APRICOT = '#e2f4ee', '#eaf1fb', '#fff0e0'
FONT = {'cn':('Hiragino Sans GB',0), 'title':('Hiragino Sans GB',2),
        'num':('Menlo',0), 'bold':('Menlo',1)}
SCALE=2


def measurements():
    records={h:{} for h in HEADS}
    counts=set()
    with (ROOT/'data/rope.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            h=int(row['head'])
            if int(row['layer'])!=2 or h not in HEADS:
                continue
            i=int(row['i'])
            if row['model']!='partial08' or int(row['kv_head'])!=3 or i in records[h]:
                raise ValueError((h,i,'bad metadata'))
            counts.add(int(row['n_pairs']))
            r={key:float(row[key]) for key in ('A','B','theta','C','a','rho','mean_C')}
            theta,c,a=r['theta'],r['C'],r['a']
            assert math.isclose(theta,100000**(-i/16),rel_tol=1e-12)
            assert 0<a<=math.tau/theta and c>0 and 0<=r['rho']<=1.0000001
            assert math.isclose(c/r['mean_C'],r['rho'],rel_tol=1e-11)
            # Verify both parameterizations at every integer distance.
            r['y']=[(r['A']*math.cos(theta*d)+r['B']*math.sin(theta*d))/math.sqrt(128) for d in D]
            err=max(abs(v-c*math.cos(theta*(d-a))/math.sqrt(128)) for d,v in enumerate(r['y']))
            assert err<1e-10
            records[h][i]=r
    assert len(counts)==1 and all(sorted(rows)==list(range(16)) for rows in records.values())
    return records,counts.pop()


def combine(rows):
    def sum_except(skip):
        return [math.fsum(rows[i]['y'][d] for i in range(16) if i!=skip) for d in D]
    full,minus=sum_except(None),sum_except(7)
    assert full.index(max(full))==1 and minus.index(max(minus))==428
    return full,minus


@lru_cache(maxsize=64)
def font(kind,size):
    name,index=FONT[kind]
    return ImageFont.truetype('/System/Library/Fonts/'+name+'.ttc',size*SCALE,index=index)


def num(x,n=6):
    return f'{x:.{n}g}' if abs(x)>=1e-4 else f'{x:.{n-1}e}'


class Chart:
    def __init__(self,w,h):
        self.w,self.h=w,h
        self.im=Image.new('RGB',(SCALE*w,SCALE*h),'white')
        self.g=ImageDraw.Draw(self.im)
        self.box(38,15,w-76,6,TEAL)

    def box(self,x,y,w,h,c):
        if w<=0 or h<=0:return
        self.g.rectangle((round(SCALE*x),round(SCALE*y),round(SCALE*(x+w))-1,round(SCALE*(y+h))-1),fill=c)

    def line(self,pts,c=RULE,w=1):
        self.g.line([(round(x*SCALE),round(y*SCALE)) for x,y in pts],fill=c,width=round(w*SCALE),joint='curve')

    def dot(self,x,y,r,c,filled=True):
        self.g.ellipse(((x-r)*SCALE,(y-r)*SCALE,(x+r)*SCALE,(y+r)*SCALE),
                       fill=c if filled else 'white',outline=c,width=round(1.8*SCALE))

    def text(self,x,y,s,kind='cn',size=22,col=INK,align='l',limit=None):
        s=str(s)
        f=font(kind,size)
        while limit and f.getlength(s)>limit*SCALE and size>14:
            size-=1
            f=font(kind,size)
        length=f.getlength(s)
        start=round(x*SCALE-{'l':0,'r':length,'c':length/2}[align])
        if start<0 or start+length>self.w*SCALE or (limit and length>limit*SCALE):
            raise ValueError(f'Text overflow: {s}')
        _,a,_,b=f.getbbox('0' if kind in ('num','bold') else '国')
        self.g.text((start,round(y*SCALE-(a+b)/2)),s,font=f,fill=col)

    def save(self,path):
        self.im.save(path,dpi=(192,192),compress_level=5)
        print(path,self.im.size,flush=True)
        self.im.close()


def combined_strip(fig,y,xs,height,full,minus):
    """Aligned near, full and far views, with the same y scale throughout."""
    for col,((left,right),start,stop) in enumerate(zip(xs,(0,0,420),(16,512,436))):
        X=lambda d:left+(right-left)*(d-start)/(stop-start)
        Y=lambda v:y+height*(16-v)/32
        main=col==1
        if main:
            fig.box(left,y,X(16)-left,height,MINT)
            fig.box(X(420),y,X(436)-X(420),height,APRICOT)
        else:
            fig.box(X(start+1 if col==0 else 428)-9,y,18,height,MINT if col==0 else APRICOT)
        xticks=range(0,513,64) if main else range(start,stop+1,2)
        for t in xticks:
            xx=X(t)
            fig.line([(xx,y),(xx,y+height)],'#e5edf2')
            fig.text(xx,y+height+18,t,'num',17,SUB,'c')
        for tick in (-16,-8,0,8,16):
            fig.line([(left,Y(tick)),(right,Y(tick))],RULE if tick else '#91a8b8',1 if tick else 1.6)
            fig.text(left-9,Y(tick),tick,'num',16,SUB,'r')
        if main:
            fig.line([(X(d),Y(full[d])) for d in D],TEAL,1.45)
            fig.dot(X(1),Y(full[1]),4.8,TEAL)
        else:
            for values,c in [(minus,ORANGE),(full,TEAL)]:
                pts=[(X(d),Y(values[d])) for d in range(start,stop+1)]
                fig.line(pts,c,2.8)
                for xx,yy in pts:fig.dot(xx,yy,3.4,c,False)
            peak=1 if col==0 else 428
            fig.dot(X(peak),Y(full[peak] if col==0 else minus[peak]),6.5,TEAL if col==0 else ORANGE)


def overview(records,count):
    fig=Chart(2280,1830)
    label,box=fig.text,fig.box
    label(38,70,'第 2 层 KV3    /    六个查询头的 RoPE 合成曲线','title',42)
    label(2242,70,'0.8B  Partial RoPE    /    每头 '+f'{count:,} 个可见位置对','cn',24,SUB,'r')
    label(38,132,'六个头的最高点都在 d = 1。仅从固定系数之和中减去 i = 7 后，六个最高点都移到 d = 428。','title',27,TEAL)
    label(2242,132,'横轴 d = m - n（token）','cn',24,SUB,'r')
    box(38,169,2204,65,'#f0f5f8')
    for x,c,t in ((66,TEAL,'16 项合成'),(360,ORANGE,'减去 i = 7')):
        fig.line([(x,201),(x+56,201)],c,3)
        fig.dot(x+28,201,5,c,False)
        label(x+74,201,t,'title',23,c)
    label(705,201,'实心点标出全窗整数距离上的最大值','cn',22,SUB)
    label(2219,201,'纵轴统一为缩放后的旋转项分数，范围为 -16 至 16','cn',22,SUB,'r')
    xs=((287,750),(824,1690),(1764,2227))
    label(38,277,'查询头','title',24)
    for j,(l,r) in enumerate(xs):
        label((l+r)/2,277,('近端    d = 0–16','完整窗口    d = 0–512    /    仅画 16 项合成','远端    d = 420–436')[j],'title',24,INK,'c')
    for j,h in enumerate(HEADS):
        y=330+j*222
        full,minus=combine(records[h])
        index=max(records[h],key=lambda i:records[h][i]['C'])
        box(38,y-12,187,179,'#f3f6f9')
        label(53,y+13,f'Q{h}','bold',32)
        label(53,y+51,f'最大 C 在 i = {index}','cn',19,SUB)
        label(53,y+96,f'峰值  {max(full):.3f}','title',20,TEAL)
        label(53,y+136,f'去 7  {max(minus):.3f}','title',20,ORANGE)
        combined_strip(fig,y,xs,157,full,minus)
        box(38,y+200,2204,1,RULE)
    label(38,1686,'F(d) = Σ [Aᵢ cos(θᵢ d) + Bᵢ sin(θᵢ d)] / √128','bold',25,INK)
    label(2242,1686,'对 16 个平面求和。A、B 为全体可见位置对的平均系数。','cn',22,SUB,'r')
    label(38,1738,'横轴为向前距离，0 表示当前位置，1 表示前一个位置。全窗浅绿与浅橙色带对应左右两段放大图。','cn',22,SUB)
    label(38,1785,'这些曲线仅描述固定平均系数的旋转项，不含其余 96 维 NoPE，也未计算 softmax。仅凭这些曲线无法确定实际注意力的最高点。','cn',22,SUB)
    fig.save(ROOT/'waves.png')


def component(fig,x,y,slot,row):
    w=1284
    t,c,a,rho=(row[k] for k in ('theta','C','a','rho'))
    values=row['y']
    period=math.tau/t
    top,base=y+108,y+241
    peak=values.index(max(values))
    color={0:ORANGE,7:TEAL}.get(slot,BLUE)
    fill={0:APRICOT,7:MINT}.get(slot,SKY)
    fig.box(x,y,w,50,fill)
    fig.box(x,y,106,50,color)
    fig.text(x+53,y+25,f'i = {slot}','bold',22,'white','c')
    labels=[(120,'θ',num(t),282),(410,'C',num(c),219),(635,'a',num(a),256),(899,'ρ',f'{rho:.5f}',184)]
    for px,name,s,limit in labels:
        fig.text(x+px,y+25,f'{name} = {s}','bold',21,INK,'l',limit)
    fig.text(x+w-13,y+25,f'峰 d = {peak}','title',20,color,'r',181)
    fig.text(x+95,y+76,'近端    d = 0–16','title',19,SUB)
    fig.text(x+516,y+76,'全窗    d = 0–512','title',19,SUB)
    fig.text(x+w-13,y+76,f'周期 {num(period)} token     /     窗内 {num(512/period,4)} 周','cn',19,SUB,'r',544)
    # A common vertical range within each plane, independent of other planes.
    low,high=min(values),max(values)
    span=high-low
    assert span>0
    lo,hi=low-.08*span,high+.08*span
    Y=lambda v:base-(base-top)*(v-lo)/(hi-lo)
    precision=max(1,math.ceil(-math.log10(span/2))+1)
    # Label actual extrema, preserving small differences in slow oscillators.
    ticks=[low,(low+high)/2,high]
    for j,(left,right,end) in enumerate(((x+100,x+382,16),(x+514,x+w-17,512))):
        X=lambda d:left+(right-left)*d/end
        for v in ticks:
            yy=Y(v)
            fig.line([(left,yy),(right,yy)],RULE,1)
            label=0. if round(v,precision)==0 else v
            fig.text(left-9,yy,f'{label:.{precision}f}','num',17,SUB,'r',88)
        if lo<=0<=hi:
            fig.line([(left,Y(0)),(right,Y(0))],'#90a8bb',1.5)
        if not j:
            fig.box(X(1)-5,top,10,base-top,fill)
        for d in range(0,end+1,4 if not j else 64):
            xx=X(d)
            fig.line([(xx,top),(xx,base)],'#e0e9ef')
            fig.text(xx,base+17,d,'num',17,SUB,'c')
        pts=[(X(d),Y(values[d])) for d in range(end+1)]
        fig.line(pts,color,2.6 if not j or slot>2 else 1.65)
        if not j:
            for px,py in pts:fig.dot(px,py,3.2,color,False)
        if peak<=end:
            fig.dot(X(peak),Y(values[peak]),5.5,color)
    fig.box(x,y+281,w,1,RULE)


def per_head(head,records,count,dest):
    fig=Chart(2700,2968)
    text,box=fig.text,fig.box
    full,minus=combine(records)
    text(38,69,f'第 2 层   Q{head} / KV3    ·    16 个 RoPE 平面的分解','title',43)
    text(2662,69,f'0.8B  Partial RoPE    /    {count:,} 个可见位置对','cn',26,SUB,'r')
    text(38,133,'fᵢ(d) = [Aᵢ cos(θᵢ d) + Bᵢ sin(θᵢ d)] / √128','bold',26,INK)
    text(2662,133,'横轴 d 为向前距离（token），纵轴为该项的缩放分数。每个平面独立定标，同一平面左右两图共用纵轴。','title',23,TEAL,'r')
    box(38,170,2624,61,'#f2f6f8')
    text(59,200,'合成曲线','title',23)
    for x,col,s in [(249,TEAL,f'全部 16 项    /    最大值 {max(full):.3f}，d = 1'),
                    (941,ORANGE,f'减去 i = 7    /    最大值 {max(minus):.3f}，d = 428')]:
        fig.line([(x,200),(x+56,200)],col,3)
        text(x+74,200,s,'title',22,col)
    text(2640,200,'中图为完整窗口，仅画 16 项之和。左右为两段局部放大图。','cn',21,SUB,'r')
    combined_strip(fig,264,((91,711),(802,1898),(1990,2636)),149,full,minus)
    text(38,485,'逐项曲线','title',28)
    text(261,485,'θ 为弧度 / token，C 为未缩放振幅，a 为最小正峰位（token），ρ 为相位一致性。','cn',22,SUB)
    text(2662,485,'实心点和“峰 d”标出 0–512 整数距离内的最大值。','title',22,INK,'r')
    for slot in range(16):
        component(fig,38+(slot%2)*1340,526+(slot//2)*291,slot,records[slot])
    text(38,2884,'每个平面的 C 由平均余弦与正弦系数合成，曲线振幅为 C / √128。慢频率在窗口内可能仅走过一个周期的一小部分，纵轴会放大微小变化。','cn',22,SUB)
    text(38,2931,'d = m - n。曲线连接整数距离上的固定系数值，不含 96 维 NoPE 或 softmax。跨平面比较大小请读纵轴刻度或 C。','cn',22,SUB)
    fig.save(dest/f'Q{head}.png')


if __name__=='__main__':
    records,count=measurements()
    dest=ROOT/'figures'
    dest.mkdir(exist_ok=True)
    overview(records,count)
    for h in HEADS:
        per_head(h,records[h],count,dest)
