"""Draw direct 128-dimensional dot products, without attention scaling."""
from analyze import *
from PIL import Image, ImageFont,ImageDraw
from functools import lru_cache
N=2
ink='#162f44';sub='#466174';teal='#007565';navy='#285795';orange='#c65310';grid='#d8e4e9';mint='#e8f5f2';muted='#728aa4'
@lru_cache(maxsize=72)
def font(s,style):
    f,i={'n':('Menlo',0),'b':('Menlo',1),'c':('Hiragino Sans GB',0),'t':('Hiragino Sans GB',2)}[style]
    return ImageFont.truetype('/System/Library/Fonts/'+f+'.ttc',N*s,index=i)
def start(w,h):
    global im,draw
    im=Image.new('RGB',(w*N,h*N),'white');draw=ImageDraw.Draw(im)
def xy(x,y):return (round(x*N),round(y*N))
def label(x,y,s,size=20,c=ink,style='c',anchor='lm'):
    draw.text(xy(x,y),str(s),font=font(size,style),fill=c,anchor=anchor)
def line(points,c,w=1):
    draw.line([xy(*v) for v in points],fill=c,width=round(w*N),joint='curve')
def bar(x,y,u,v,c):draw.rectangle([xy(x,y),xy(u,v)],fill=c)
def dot(x,y,r,c,stroke='white',w=1):
    draw.ellipse([xy(x-r,y-r),xy(x+r,y+r)],fill=c,outline=stroke,width=round(w*N))
def dashed(x0,x1,y,c,width=2):
    for x in range(round(x0),round(x1)-3,17):line([(x,y),(min(x+10,x1),y)],c,width)
def main():
    data=read('qk_by_distance.csv')
    assert len(data)==513
    start(1760,1824)
    bar(37,15,1723,21,teal)
    label(37,67,'第 2 层六个头的 Q · K，都在前一位达到最高值',41,ink,'t')
    label(1723,66,'0.8B   /   KV3   /   SWA 512',24,teal,'b','rm')
    label(39,124,'纵轴为 128 维平均原始内积，包含 96 维 NoPE，未除以 √128。横轴 d = m - n。',24,sub)
    line([(1130,123),(1178,123)],teal,4);label(1190,124,'旋转后',22,teal,'t')
    dashed(1310,1362,123,muted,3);label(1373,124,'旋转前',22,sub)
    dot(1517,123,8,orange);label(1536,124,'峰值 d = 1',22,orange,'t')
    bar(37,160,1723,215,ink)
    label(56,187,'头 / 峰值',22,'white','t');label(485,187,'近距离放大   ·   0 至 16',23,'white','t','mm')
    label(1280,187,'完整窗口   ·   0 至 512',23,'white','t','mm')
    for k,h in enumerate(H):
        y0=242+248*k;y1=y0+182
        a,b=(np.array([float(r[key])for r in data])for key in (f'Q{h}',f'pre_Q{h}'))
        assert a.argmax()==1
        label(43,y0+44,f'Q{h}',34,ink,'b');label(43,y0+94,f'{a[1]:.2f}',26,orange,'b')
        label(43,y0+142,'次高 d = '+str(np.argsort(-a)[1]),18,sub)
        for detail in (True,False):
            if detail:x0,x1,L,mn,mx=239,784,16,-40,200
            else:x0,x1,L,mn,mx=900,1703,512,-160,200
            X=lambda i:x0+(x1-x0)*i/L
            Y=lambda v:y0+(mx-v)*(y1-y0)/(mx-mn)
            ticks=[0,1,2,4,6,8,10,12,14,16] if detail else list(range(0,513,64))
            if detail:bar(X(.58),y0,X(1.42),y1,'#fff1e5')
            for v in ([0,50,100,150,200] if detail else [-150,-75,0,75,150]):
                line([(x0,Y(v)),(x1,Y(v))],'#99adb9' if v==0 else grid,1.25 if v==0 else 1)
                label(x0-12,Y(v),str(v),18,sub,'n','rm')
            for d in ticks:
                if d!=1:line([(X(d),y0),(X(d),y1)],'#e1e9ed')
                label(X(d),y1+22,str(d),19 if detail else 18,orange if d==1 else sub,'b' if d==1 else 'n','mm')
            if detail:
                for d in range(L):
                    for t0,t1 in [(0,.29),(.5,.79)]:
                        line([(X(d+s),Y(b[d]*(1-s)+b[d+1]*s)) for s in [t0,t1]],muted,2.5)
            else:
                for d in range(0,L,10):
                    line([(X(i),Y(b[i]))for i in range(d,min(L,d+6)+1)],muted,2)
            line([(X(d),Y(a[d])) for d in range(L+1)],teal,3 if detail else 1.5)
            if detail:
                for d in range(L+1):dot(X(d),Y(a[d]),4.2,teal,w=.8)
            dot(X(1),Y(a[1]),7 if detail else 5,orange,w=1)
        if k!=5:line([(37,y1+51),(1723,y1+51)],'#c9d7de')
    label(492,1727,'向前距离  m - n（token）',22,ink,'t','mm')
    label(1301,1727,'向前距离  m - n（token）',22,ink,'t','mm')
    bar(37,1757,1723,1759,grid)
    label(40,1789,'各距离使用同一批 262,289 个查询，每个查询都有完整的 512 步同文档历史。0 为自身，1 为前一个 token。两列纵轴范围不同。',21,sub)
    im.save(P/'qk.png')
def table():
    start(1600,1264)
    bar(38,14,1562,20,teal)
    label(40,65,'第 2 层  Q18–Q23   /   16 个频率的合成振幅',37,ink,'t')
    label(1557,64,'0.8B    /    Partial RoPE',24,teal,'b','rm')
    label(40,122,'每个头按全部可见位置对分别平均余弦与正弦系数，再取向量长度。数值未缩放。',23,sub)
    dot(1268,122,9,teal);label(1288,122,'最大项',22,teal,'t')
    dot(1430,122,9,navy);label(1450,122,'第二大项',22,navy,'t')
    r=read('amplitudes.csv')
    vals=np.array([[float(z[f'Q{h}']) for h in H]for z in r])
    order=np.argsort(-vals,axis=0)
    xs=[84,254,468]+[651+j*165 for j in range(6)]
    bar(38,164,1562,224,ink)
    for j,(x,v) in enumerate(zip(xs,['i','角频率','周期 / token']+[f'Q{h}' for h in H])):
        label(x,194,v,23,'white','t'if j in (1,2) else 'b','mm')
    for i,z in enumerate(r):
        y=225+55*i
        bar(38,y,1562,y+54,'#eff4f8' if i%2==0 else '#fafcfd')
        label(xs[0],y+27,i,23,ink,'b','mm')
        label(xs[1],y+27,f"{float(z['theta']):.8f}",21,sub,'n','mm')
        label(xs[2],y+27,f"{float(z['period']):,.2f}",21,sub,'n','mm')
        for j,x in enumerate(xs[3:]):
            v=vals[i,j]
            if i in order[:2,j]:
                c=teal if i==order[0,j] else navy
                bar(x-81,y,x+81,y+54,c)
                label(x,y+27,f'{v:.3f}',25,'white','b','mm')
            else:
                bar(x-80,y+46,x-80+v/25*158,y+49,'#8fcfc3')
                label(x,y+26,f'{v:.3f}',24,ink,'n','mm')
    bar(38,1114,1562,1177,mint)
    label(60,1145,'前 8 项占 16 项振幅总和的比例',24,teal,'t')
    for j,x in enumerate(xs[3:]):
        label(x,1145,f'{100*vals[:8,j].sum()/vals[:,j].sum():.2f}%',23,teal,'b','mm')
    label(40,1219,'角频率单位为弧度 / token。每头 195,817,384 对，统计范围与逐距离原始内积图不同。振幅占比不能直接当作注意力占比。',20,sub)
    im.save(P/'amplitudes.png')
if __name__=='__main__':main();table()
