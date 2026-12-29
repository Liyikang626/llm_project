from window_analysis import P,read,x,scale
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
from pathlib import Path
import numpy as np

S=2
im=Image.new('RGB',(1570*S,1090*S),'white')
dr=ImageDraw.Draw(im)
ink='#163047';muted='#4a6379';faint='#dbe5eb';teal='#00756c';blue='#315ca0';orange='#bd550f';violet='#764697'
@lru_cache(None)
def font(size,weight):
    return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',size*S,index=2 if weight else 0)
def t(x,y,txt,s=19,col=ink,b=False,align='l'):
    f=font(s,b) if not set(txt)&{'−','²'} else ImageFont.truetype('/System/Library/Fonts/Menlo.ttc',s*S,index=int(b))
    tx=x*S-{'l':0,'r':1,'m':.5}[align]*f.getlength(txt)
    a,p,c,q=f.getbbox('国')
    assert tx>=0 and tx+f.getlength(txt)<im.width,(txt,tx)
    dr.text((tx,y*S-(p+q)/2),txt,fill=col,font=f)
def rect(x,y,w,h,col):
    dr.rectangle((x*S,y*S,(x+w)*S,(y+h)*S),fill=col)
def line(coords,col,width=1):
    dr.line([(round(a*S),round(b*S)) for a,b in coords],fill=col,width=round(S*width),joint='curve')
def dot(u,v,r,col):
    dr.ellipse(((u-r)*S,(v-r)*S,(u+r)*S,(v+r)*S),fill=col)
def leg(x,y,s,col,dashed=False):
    if dashed:
        for j in range(3):line([(x+j*12,y),(x+j*12+7,y)],col,3)
    else:line([(x,y),(x+31,y)],col,3.5)
    t(x+41,y,s,17,col,True)
rows=read('single_frequencies.csv')
def fs(m,i):
    f={}
    for r in rows:
        if r['model']==m and int(r['i'])==i:
            u=x*100000.**(-i/16.)
            f[int(r['layer']),int(r['head'])]=(float(r['A'])*(np.cos(u)-1)+float(r['B'])*np.sin(u))/scale
    return f
def median(m,i):return np.median(list(fs(m,i).values()),axis=0)
def axes(a,b,top,bottom,low,step):
    ux=lambda j:a+(b-a)*j/512
    vy=lambda y:top+y/low*(bottom-top)
    for j in [0,128,256,384,512]:
        line([(ux(j),top),(ux(j),bottom)],faint)
        t(ux(j),bottom+23,str(j),17,muted,False,'m')
    for k in np.arange(0,low-.01,-step):
        line([(a,vy(k)),(b,vy(k))],faint if k else '#a5b8c8',1.5 if not k else 1)
        t(a-12,vy(k),str(int(k)).replace('-','−'),17,muted,False,'r')
    t((a+b)/2,bottom+54,'距离 x  /  token',17,muted,False,'m')
    def plot(y,col,dash=False):
        pts=[(ux(j),vy(v)) for j,v in enumerate(y)]
        if dash:
            for j in range(0,513,14):line(pts[j:j+9],col,2.6)
        else:
            line(pts,col,3.5)
            dot(*pts[-1],4,col)
    return plot

rect(44,16,1482,5,teal)
t(44,65,'去掉 i = 7、8 后，i = 9 在窗口内形成平滑的距离惩罚',35,ink,True)
t(1524,66,'SWA    /    0–512 token',20,teal,True,'r')
t(44,115,'纵轴表示单频分数相对距离 0 的变化，已除以 √128。曲线越低，远处位置在这一项上受到的惩罚越大。',21,muted)
line([(44,150),(1526,150)],faint,1.4)
line([(781,181),(781,650)],faint,1.4)
t(44,194,'所有局部头的中位曲线',26,ink,True)
t(812,194,'第 2 层 Q06 的单频曲线',26,ink,True)
leg(44,241,'原始 0.1B · i = 7',blue)
leg(272,241,'原始 0.8B · i = 7',violet,True)
leg(511,241,'重训 0.1B · i = 9',teal)
leg(812,241,'原始 0.1B · i = 7',blue)
leg(1054,241,'重训 0.1B · i = 9',teal)
leg(1293,241,'i = 9 线性拟合',orange,True)
p=axes(95,731,286,572,-6,1)
p(median('baseline',7),blue)
p(median('partial08',7),violet,True)
p(median('drop78',9),teal)
p=axes(868,1490,286,572,-16,4)
p(fs('baseline',7)[2,6],blue)
y=fs('drop78',9)[2,6]
p(y,teal)
u,v=np.polyfit(x,y,1)
p(u*x+v,orange,True)
t(883,515,'斜率',18,orange,True)
t(928,515,'−0.0271',18,orange,True)
t(883,548,'R² = 0.9982',18,orange,True)
line([(44,670),(1526,670)],faint,1.4)
t(44,712,'只调本层的 QK 归一化增益，解释不了 i = 9 的振幅增长',26,ink,True)
t(1524,713,'逐对振幅均值  /  未除以 √128',18,muted,False,'r')
bounds=[r for r in read('gain_bounds.csv') if r['reference']=='partial47172']
for r,(k,label,c) in enumerate([('old_mu','四卡对照 47172',blue),('mu_bound','只换本层增益的上界',orange),('retrained_mu','去掉 7、8 后重训',teal)]):
    yy=776+r*55
    val=np.mean([float(v[k]) for v in bounds])
    t(45,yy,label,20,ink,True)
    rect(306,yy-11,768,22,'#f1f5f8')
    rect(306,yy-11,768*val/108,22,c)
    t(1095,yy,f'{val:.2f}',21,c,True)
rect(1216,748,309,167,'#eaf6f2')
t(1371,786,'第 2 层单独统计',20,teal,True,'m')
t(1371,832,'只换增益   ≤ 8.41',20,ink,False,'m')
t(1371,875,'重训实测   143.29',21,teal,True,'m')
line([(44,947),(1526,947)],faint,1.4)
t(44,982,'上图固定各头在 32 行验证文本上的平均系数，只扫描旋转距离。左图分别汇总 60、360、60 个头，右图的同编号头未必功能相同。',18,muted)
t(44,1021,'下图对照组和重训组均为 0.1B，先在每个头内对可见位置对求平均，再对 60 个头求平均。只换增益时固定该层增益前的 Q 和 K。',18,muted)
t(44,1060,'曲线描述单个频率对注意力分数的贡献。真实注意力还取决于其他频率、内容内积和 softmax。',18,teal,True)
im.save(P/'mechanism.png')
