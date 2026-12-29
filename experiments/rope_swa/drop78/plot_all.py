"""Plot all 20 logged curves with a late zoom and a close-up of the leading six."""
import math,csv
from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageFont, ImageDraw
import json,re
from summarize import ROOT
steps=[*range(200,3801,200),3815]
def read(path):
    with path.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    assert [int(r['step']) for r in rows]==steps
    return {k:[float(r[k]) for r in rows] for k in rows[0] if k!='step'}

v=read(ROOT/'all_val_loss.csv')
rank=sorted(v,key=lambda k:v[k][-1])
assert len(rank)==20 and rank[-1]=='nope'
detail=['baseline','partial47172','full','swa16_nope','partial','swa16_alibi','drop78']
series=[1000*(v[k][j]-v['partial47172'][j]) for k in detail for j in range(9,20)]
lo=math.floor(min(series));hi=math.ceil(max(series))
extra={'steps':steps,'values':v}
html=(ROOT.parent/'sparse_swa/curves/explore.html').read_text()
html=re.sub(r'(?<=id="dataset">).*?(?=</script>)',json.dumps(extra,separators=(',',':')),html,count=1)
html=html.replace('19 组','20 组').replace('const labels={',"const labels={drop78:'去掉 i = 7、8',").replace('const colors={',"const colors={drop78:'#CF207C',")
html=html.replace('SWA16 指局部层保留','新模型去掉 i = 7、8，保留其余 14 对。SWA16 指局部层保留')
(ROOT/'all_val_loss.html').write_text(html)
z=3
W,H=2140,1540
im=Image.new('RGB',(W*z,H*z),'white')
p=ImageDraw.Draw(im)
ink,sub,grid,rule='#142C43','#496179','#DDE6EE','#BDCDD9'
green='#007250'
spec={
 'drop78':('去掉 i = 7、8','#CF207C','d',0),
 'swa16_alibi':('8 对 + ALiBi',green,'o',0),
 'swa16_nope':('8 对 + NoPE','#769115','s',0),
 'full':('Full RoPE','#CE3240','d',0),
 'partial47172':('Partial  ·  4 卡','#132940','s',0),
 'partial':('Partial  ·  8 卡','#E3840B','t',9),
 'baseline':('Partial  ·  原始','#687582','o',5),
 'nope':('全 NoPE','#964326','d',0),
}
for f,lab,pal in [('i7','i = 7',['#123887','#005C9F','#0A8AAE','#3370BC','#5294D6','#045067','#728EB5','#259E9B']),
                  ('i5678','i = 5–8',['#55358F','#B05DA8','#8664D3','#862584'])]:
    for n,c in enumerate(pal):
        d=128>>n
        spec[f+'_d'+str(d)]=(lab+'   /   √'+str(d),c,'osdt'[n%4],(0,10,4,0,9,0,6,12)[n])
assert set(spec)==set(rank)
@lru_cache(None)
def font(a,b):
    name,i={'txt':('Hiragino Sans GB.ttc',0),'cap':('Hiragino Sans GB.ttc',2),
        'num':('Menlo.ttc',0),'bold':('Menlo.ttc',1)}[b]
    return ImageFont.truetype('/System/Library/Fonts/'+name,a*z,index=i)
def pt(x,y):return round(x*z),round(y*z)
def box(x,y,X,Y,color):p.rectangle((*pt(x,y),*pt(X,Y)),fill=color)
def text(x,y,t,size=22,c=ink,b='txt',a='lm'):
    p.text(pt(x,y),str(t),fill=c,font=font(size,b),anchor=a)
def line(x,y,X,Y,c=grid,w=1):
    p.line([pt(x,y),pt(X,Y)],fill=c,width=max(1,round(w*z)))
def mark(k,x,y,r):
    _,c,s,_=spec[k]
    if s=='o':p.ellipse((*pt(x-r,y-r),*pt(x+r,y+r)),fill=c)
    elif s=='s':box(x-.87*r,y-.87*r,x+.87*r,y+.87*r,c)
    elif s=='t':p.polygon([pt(x+a*r,y+b*r) for a,b in [(0,-1.3),(1.15,.85),(-1.15,.85)]],fill=c)
    elif s=='d':p.polygon([pt(x+a*r,y+b*r) for a,b in [(0,-1.24),(1.24,0),(0,1.24),(-1.24,0)]],fill=c)
def seg(k,x,y,X,Y,w):
    _,c,_,dash=spec[k]
    if not dash:
        line(x,y,X,Y,c,w)
        return
    L=math.hypot(X-x,Y-y)
    if not L:return
    for i in range(0,math.ceil(L),dash+5):
        a=i/L
        b=min(i+dash,L)/L
        line(x+(X-x)*a,y+(Y-y)*a,x+(X-x)*b,y+(Y-y)*b,c,w)
def block(x,y,number,name):
    text(x,y,number,25,green,'bold')
    text(x+52,y,name,28,ink,'cap')
def axis(x,y,X,Y,lo,hi,t0,ticks,xt,fmt,mini=False):
    sx=lambda t:x+(t-t0)/(3815-t0)*(X-x)
    sy=lambda q:Y-(q-lo)/(hi-lo)*(Y-y)
    size=16 if mini else 20
    for t in xt:
        line(sx(t),y,sx(t),Y,'#EAF0F5',.9)
        text(sx(t),Y+(18 if mini else 27),t,size,sub,'num','mm')
    for q in ticks:
        yy=sy(q)
        line(x,yy,X,yy,grid if q else rule,1.0 if q else 1.7)
        text(x-15,yy,fmt(q),size,sub,'num','rm')
    line(x,Y,X,Y,rule,1.2)
    return sx,sy
def graph(keys,sx,sy,begin,mode):
    for k in keys:
        arr=[]
        for j,t in enumerate(steps):
            if t<begin:continue
            a=v[k][j] if mode!='mini' else (v[k][j]-v['partial47172'][j])*1e3
            x,y=sx(t),sy(a)
            arr.append((x,y))
        w=(3.3 if k in ['swa16_alibi','nope','i7_d4','i5678_d16','drop78'] else 2.3)
        if mode=='mini':w=2.1
        for start,end in zip(arr,arr[1:]):seg(k,*start,*end,w)
        for a,b in arr:mark(k,a,b,3.7 if mode!='mini' else 3.0)
# Header
box(0,0,2140,7,green)
text(45,63,'0.1B 位置编码实验  /  验证损失曲线',44,ink,'cap')
text(2090,60,'20 组模型     ×     20 次验证     ·     3,815 步',26,ink,'cap','rm')
text(47,119,'所有曲线取自训练日志。粉色曲线为局部层去掉 i = 7、8 后从头训练的模型，保留其余 14 对旋转。',24,sub)
line(45,153,2095,153,rule,1.5)
line(1448,176,1448,1462,rule,1.3)
# Entire training trajectory
block(46,198,'01','完整训练曲线')
text(1403,198,'验证损失（nats/token）  ·  越低越好',21,sub,'txt','rm')
sx,sy=axis(119,248,1387,686,1.9,4.52,200,[2,2.5,3,3.5,4,4.5],[200,600,1000,1400,1800,2200,2600,3000,3400,3815],lambda t:f'{t:.1f}')
graph(rank[::-1],sx,sy,200,'main')
text(1377,sy(v['nope'][-1])-32,'全 NoPE   2.31751',21,spec['nope'][1],'cap','rm')
# micro differences for the six best runs
box(617,242,1412,483,'#F6F9FC')
text(642,269,'新模型及对照与四卡 Partial 的差值',21,ink,'cap')
text(1383,269,'单位  0.001 nats/token',17,sub,'txt','rm')
x2,y2=axis(705,303,1365,441,lo-.4,hi+.4,2000,[lo,0,hi],[2000,2400,2800,3200,3600,3815],lambda a:str(a).replace('-','−'),True)
graph(detail,x2,y2,2000,'mini')
text(746,757,'训练步数',20,sub,'txt','mm')
line(45,789,1411,789,rule,1.3)
# Magnified last five checks
block(46,831,'02','最后五次验证')
text(1400,831,'第 3200–3815 步  ·  全 NoPE 超出本图范围',21,sub,'txt','rm')
x3,y3=axis(120,884,1112,1387,1.973,2.097,3200,[1.98,2,2.02,2.04,2.06,2.08],[3200,3400,3600,3800],lambda t:f'{t:.2f}')
graph(rank[-2::-1],x3,y3,3200,'end')
line(x3(3815),884,x3(3815),1387,rule,.65)
text(606,1454,'训练步数',20,sub,'txt','mm')
text(1082,1454,'终点 3815',18,sub,'txt','mm')
for k,name,h in [('i7_d128','单对   /   √128',1026),('i7_d64','单对   /   √64',1070),
                 ('i7_d4','单对最低   /   √4',1150),('i5678_d16','四对最低   /   √16',1220),
                 ('baseline','原始 Partial',1275),('partial47172','四卡 Partial',1316),
                 ('swa16_alibi','8 对 + ALiBi',1374)]:
    yy=y3(v[k][-1])
    c=spec[k][1]
    line(1118,yy,1156,h,c,1.4)
    line(1156,h,1175,h,c,1.4)
    text(1187,h,name,21,c,'cap')
# Ordered line key and exact final losses
rx=1475
block(rx,198,'03','第 3815 步排名')
text(2094,198,'按未舍入值排序',19,sub,'txt','rm')
box(rx,239,2096,290,ink)
for x,t,a in [(1503,'#','mm'),(1560,'曲线','mm'),(1618,'模型  /  旋转项分母','lm'),(2077,'验证损失','rm')]:
    text(x,264,t,20,'white','cap',a)
for j,k in enumerate(rank):
    yy=317+50*j
    if j==0:color='#E5F5EE'
    elif k=='drop78':color='#FDEAF4'
    elif k=='i5678_d16':color='#F5ECFD'
    elif k=='i7_d4':color='#E6F3FA'
    else:color='white' if j%2 else '#F5F8FA'
    box(rx,yy-24,2096,yy+24,color)
    a,c,s,dash=spec[k]
    if k in (rank[0],'drop78','i5678_d16','i7_d4'):box(rx,yy-24,rx+4,yy+24,c)
    text(1506,yy,f'{j+1:02d}',19,sub,'num','mm')
    seg(k,1537,yy,1594,yy,3.4)
    mark(k,1565,yy,5.8)
    text(1618,yy,a,22,ink,'cap' if k in (rank[0],'drop78','i5678_d16','i7_d4') else 'txt')
    text(2077,yy,f'{v[k][-1]:.6f}',24,ink,'bold' if k in (rank[0],'drop78','i5678_d16','i7_d4') else 'num','rm')
    if k in ('i5678_d128','i7_d128'):line(rx,yy+25,2096,yy+25,rule,1.3)
line(rx,1320,2096,1320,rule,1.3)
text(1479,1358,'单对保留 i = 7，四对保留 i = 5–8。',21,sub)
text(1479,1398,'两种八对方案均保留 i = 0–7。',21,sub)
text(1479,1438,'三条 Partial 分别对应三次独立训练。',21,sub)
line(45,1480,2095,1480,rule,1.5)
text(46,1511,'每 200 步验证一次，最后一次在第 3815 步。折线连接相邻实测点，未平滑。',20,sub)
text(2092,1511,'验证集  /  ClimbMix  ·  MegaMath-Web-Pro  ·  SwallowCode-v2',20,sub,'txt','rm')
im=im.resize((W*2,H*2),Image.Resampling.LANCZOS)
im.save(ROOT/'all_val_loss.png')
