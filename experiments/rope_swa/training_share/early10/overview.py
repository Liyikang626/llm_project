"""SWA summary vs. individual 47172 weights. No extrapolation beyond the last sample."""
from pathlib import Path
from PIL import Image, ImageDraw
import csv, math
from plot import font, SCALE, ROOT, SUB, INK, GRID, TEAL, separate
ORANGE='#b85914'
PURPLE='#7957a0'
W,H=1560,1070

def render():
    with (ROOT/'steps.csv').open() as f: steps=list(csv.DictReader(f))
    main={int(r['step']):r for r in steps if r['run']=='replay'}
    original={int(r['step']):r for r in steps if r['run']=='original47172'}
    ts=sorted(main)
    assert len(ts)==45 and len(original)==11
    m=lambda t:100*float(main[t]['SWA_nope'])
    other=lambda t:100*float(original[t]['SWA_nope'])
    a,b=min(((t,t+10) for t in range(0,400,10)),key=lambda ab:m(ab[1])-m(ab[0]))
    low=min(ts,key=m)
    max_diff=max(abs(other(t)-m(t)) for t in original)
    picture=Image.new('RGB',(W*SCALE,H*SCALE),'white')
    drawing=ImageDraw.Draw(picture)
    def txt(x,y,s,kind='body',size=21,color=INK,align='l',limit=None):
        f=font(kind,size)
        width=f.getlength(s)
        px=round(x*SCALE-width*dict(l=0,r=1,c=.5)[align])
        _,t,_,b=f.getbbox(s)
        assert px>=0 and px+width<=W*SCALE and (limit is None or width<=limit*SCALE),s
        drawing.text((px,round(y*SCALE-(t+b)/2)),s,font=f,fill=color)
    def line(coords,color,w=1):
        drawing.line([(round(x*SCALE),round(y*SCALE)) for x,y in coords],fill=color,width=round(SCALE*w),joint='curve')
    def box(x1,y1,x2,y2,color):
        drawing.rectangle([round(v*SCALE) for v in (x1,y1,x2,y2)],fill=color)
    def circle(x,y,color,r,inner='white'):
        drawing.ellipse([round(v*SCALE) for v in (x-r,y-r,x+r,y+r)],fill=inner,outline=color,width=round(2.15*SCALE))
    def diamond(x,y,r=7):
        pts=[(x,y-r),(x+r,y),(x,y+r),(x-r,y),(x,y-r)]
        drawing.polygon([(u*SCALE,v*SCALE) for u,v in pts],fill=ORANGE)
        line(pts,'white',1)
    def legend(x,y,color,title,orig=False):
        if orig:
            diamond(x+16,y,8)
        else:
            line([(x,y),(x+34,y)],color,4)
            circle(x+17,y,color,5)
        txt(x+47,y,title,'body',21,color)
    L,R=104,1300
    xx=lambda t:L+(R-L)*t/400
    def grid(top,bottom,vmax,tick,pct=False):
        yy=lambda v:bottom-(bottom-top)*v/vmax
        if pct:
            box(xx(a),top,xx(b),bottom,'#e1f3ed')
        for v in range(0,vmax+1,tick):
            line([(L,yy(v)),(R,yy(v))],GRID,1)
            txt(L-15,yy(v),str(v)+('%' if pct else ''),'digit',19,SUB,'r')
        for t in range(0,401,50):
            line([(xx(t),top),(xx(t),bottom)],GRID,1)
            txt(xx(t),bottom+25,str(t),'digit',19,SUB,'c')
        for j in range(top,bottom,12):
            line([(xx(382),j),(xx(382),min(bottom,j+6))],'#98a8ae',1.5)
        txt(R+35,bottom+25,'训练步数','body',19,SUB)
        return yy
    def series(yy,f,color,width=4):
        line([(xx(t),yy(f(t))) for t in ts],color,width)
        for t in ts:
            if t in [1,382]:continue
            circle(xx(t),yy(f(t)),color,4.7)
    box(36,12,W-36,18,TEAL)
    txt(38,66,'0.1B Partial RoPE  ·  前 400 步的 SWA 内积','title',38)
    txt(W-38,66,'5 个局部层    /    60 个查询头    /    32 条验证样本','body',22,SUB,'r')
    txt(38,122,f'整十步间降幅最大的是第 {a}–{b} 步，NoPE 份额下降 {m(a)-m(b):.2f} 个百分点。','title',24,TEAL,limit=920)
    txt(W-38,122,f'最低实测值为第 {low} 步的 {m(low):.2f}%','title',23,INK,'r')
    line([(37,155),(W-37,155)],GRID,2)
    txt(38,195,'NoPE 绝对贡献份额','title',26)
    legend(380,195,TEAL,'复跑 186027  ·  45 点')
    legend(718,195,ORANGE,'作业 47172  ·  11 点',True)
    txt(W-38,195,'第 382 步结束预热','body',20,SUB,'r')
    vmax=max(70,10*math.ceil((max(max(map(m,ts)),max(map(other,original)))+2)/10))
    y=grid(239,550,vmax,10,True)
    series(y,m,TEAL,4.6)
    for t in original: diamond(xx(t),y(other(t)),7.8)
    txt(R+28,y(m(400))-18,'复跑第 400 步','body',20,SUB)
    txt(R+28,y(m(400))+17,f'{m(400):.2f}%','bold',28,TEAL)
    txt(38,640,'两部分的平均绝对内积','title',26)
    legend(380,640,TEAL,'NoPE  ·  96 维')
    legend(718,640,PURPLE,'RoPE  ·  32 维')
    txt(W-38,640,'复跑实测值，未除以 √128','body',20,SUB,'r')
    series_keys=[('nope','NoPE',TEAL),('rope','RoPE',PURPLE)]
    f=lambda t,k:float(main[t]['SWA_mean_abs_'+k])
    cap=max(f(t,k) for t in ts for k,_,_ in series_keys)
    tick=next(t for t in [1,2,4,5,10,15,20,25,50] if 6*t>=cap)
    yy=grid(681,912,math.ceil((cap+0.3)/tick)*tick,tick)
    pts=[]
    for key,label,color in series_keys:
        series(yy,lambda t:f(t,key),color)
        pts.append((yy(f(400,key)),label,f(400,key),color))
    for (yp,label,value,color),ey in separate(pts,685,904,42):
        line([(R+6,yp),(R+13,yp),(R+28,ey)],color,2)
        txt(R+38,ey,f'{label} {value:.2f}','bold',23,color,limit=206)
    line([(38,975),(W-38,975)],GRID,2)
    txt(38,1000,'每个位置对的两块内积记为 R 和 N，份额按 Σ|N| / (Σ|R| + Σ|N|) 计算。浅绿色带标出整十步间降幅最大的区间。','body',20,SUB,limit=W-78)
    txt(38,1040,f'同一初始化，训练更新后两条轨迹有差异。11 个共同步数的 SWA 汇总差异最大为 {max_diff:.3f} 个百分点。第 4 层全局注意力单列在数据表中。','body',20,SUB,limit=W-78)
    picture.save(ROOT/'swa_0_400.png',dpi=(192,192))
if __name__=='__main__': render()
