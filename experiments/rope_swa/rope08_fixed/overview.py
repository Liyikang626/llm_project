"""A compact atlas and per-head peak recurrence, plus six readable examples."""
from analyze import *
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
from math import floor,ceil,log10
ink='#102d43';sub='#436076';local='#007866';globalc='#4656b6';muted='#6e8596';gold='#c24912';pale='#edf4f6';grid='#dae6ed'
s=2
@lru_cache(60)
def font(f,z):
    name,ix={'t':('Hiragino Sans GB',2),'c':('Hiragino Sans GB',0),'n':('Menlo',0),'b':('Menlo',1)}[f]
    return ImageFont.truetype('/System/Library/Fonts/'+name+'.ttc',int(s*z),index=ix)
class Figure:
    def __init__(self,w,h):
        self.w=w;self.im=Image.new('RGB',(s*w,s*h),'white');self.g=ImageDraw.Draw(self.im)
        self.rect(0,0,w,6,local)
    def text(self,x,y,t,z=21,c=ink,f='c',a='l'):
        self.g.text((s*x,s*y),str(t),font=font(f,z),fill=c,anchor=a+'m')
    def rect(self,x,y,u,v,c):self.g.rectangle((s*x,s*y,s*u,s*v),fill=c)
    def dot(self,x,y,r,c):self.g.ellipse((s*(x-r),s*(y-r),s*(x+r),s*(y+r)),fill=c,outline='white',width=s)
    def line(self,x,y,u,v,c=grid,l=1):self.g.line((s*x,s*y,s*u,s*v),fill=c,width=round(l*s))
    def series(self,x,y,c,l=1.5):self.g.line(list(zip((s*x).tolist(),(s*y).tolist())),c,width=round(l*s),joint='curve')
    def save(self,f):self.im.save(P/f,compress_level=4);self.im.close()
def atlas(mode,src):
    fig=Figure(2980,2140)
    fig.text(48,52,'0.8B    /    Partial RoPE    /    20 层 × 24 个查询头',28,local,'t')
    fig.text(48,119,'固定 Q、K，只改变旋转距离',52,ink,'t')
    fig.text(2930,117,src,32,ink,'t','r')
    fig.text(50,189,'所有小图共用横轴 0–512，纵轴为各头独立范围内的 32 维原始点积。每格标注此范围内的峰距，含 d = 0。',28,sub)
    for i,(t,c) in enumerate([('局部层',local),('全局层',globalc),('峰距为 1',gold)]):
        x=2270+i*224;fig.rect(x,177,x+20,198,c);fig.text(x+36,189,t,24,c,'t')
    dx,dy=116,89;xx=144;yy=292
    for j in range(4):
        x=xx+j*dx*6;fig.rect(x,232,x+dx*6-6,280,'#eaf1f5')
        fig.text(x+6,256,'K'+str(j),17,muted,'b')
    for h in range(24):
        x=xx+dx*h;fig.text(x+dx-10 if h%6==0 else x+dx/2,256,f'Q{h:02}',21,ink,'b','r' if h%6==0 else 'm')
    with np.load(P/('curves_'+mode+'.npz'))as f:
        for l in range(1,21):
            y=yy+(l-1)*dy;c=globalc if l%4==0 else local
            fig.text(46,y+dy/2,'L%02d'%l,33,c,'b')
            for h,r in enumerate(f[f'L{l:02}'][:,:513]):
                x=xx+dx*h;ix=r.argmax()
                bg='#fff1e6' if ix==1 else ('#eff1fd' if l%4==0 else '#f5f9fa')
                fig.rect(x,y,x+dx-6,y+dy-5,bg)
                X=x+5+(dx-16)*np.arange(513)/512;Y=y+dy-12-(dy-39)*(r-r.min())/np.ptp(r)
                fig.series(X,Y,c,1)
                fig.text(x+dx-11,y+14,str(ix),19,gold if ix==1 else sub,'b' if ix==1 else 'n','r')
    fig.text(48,2104,'这里只比较 0 至 512。全局层完整范围为 0 至 16,383，见逐层高清图。每条曲线保留全部 513 个整数点，不含 NoPE 和注意力缩放。',24,sub)
    fig.save('atlas_'+mode+'.png')
def recurrent():
    r=read(P/'stability.csv')
    fig=Figure(2092,1440)
    fig.text(45,46,'0.8B    /    108 对固定样本    /    20 层 × 24 个查询头',24,local,'t')
    fig.text(43,107,'每个头有多少次在 d = 1 达到最高分？',43,ink,'t')
    fig.text(46,166,'每对样本各扫一次，先逐对取峰距，再数命中次数。局部层扫 0–512，全局层扫 0–16,383，均含 d = 0。',23,sub)
    fig.text(2041,103,'5 个头   /   108 次全部命中',29,gold,'t','r')
    dx,dy=80,54;x0=122;y0=270
    colors=['#f2f5f7','#dfefed','#b7e0d7','#76c5b2','#268876','#056858','#b94a18']
    for i in range(4):
        x=x0+i*6*dx;fig.rect(x,205,x+6*dx-5,259,'#ebf1f5')
        fig.text(x+8,232,'KV'+str(i),18,muted,'b')
        for j in range(6):fig.text(x+50+(j+.5)*70,232,'Q%02d'%(6*i+j),20,ink,'b','m')
    for l in range(20):
        y=y0+dy*l
        fig.text(40,y+25,'L%02d'%(l+1),26,globalc if (l+1)%4==0 else local,'b')
        for h in range(24):
            x=x0+h*dx;v=int(r[l*24+h]['n1'])
            idx=np.searchsorted([1,11,26,55,81,108],v,side='right')
            fig.rect(x,y,x+dx-4,y+dy-4,colors[idx]);fig.text(x+38,y+25,v,23,'white' if idx>=4 else ink if v else muted,'b' if v>54 else 'n','m')
    for i,t in enumerate(['0','1–10','11–25','26–54','55–80','81–107','108']):
        x=130+205*i;fig.rect(x,1378,x+34,1403,colors[i]);fig.text(x+49,1391,t,21,ink,'n')
    fig.text(2035,1391,'绿色层号为局部层，蓝色为全局层。',22,sub,'c','r')
    fig.save('stability.png')
def examples():
    f=Figure(1710,1530)
    f.text(43,41,'0.8B    /    Partial RoPE    /    六个局部注意力头',22,local,'t')
    f.text(41,100,'固定同一对向量，扫描 513 个相对距离',42,ink,'t')
    f.text(42,154,'横轴 d = m - n，纵轴为旋转后 32 维原始点积。每张小图独立定标，橙点标出固定对的全程峰值。',22,sub)
    f.line(963,46,1013,46,local,4);f.text(1024,46,'P001   engineers × software',21,local,'b')
    f.line(1411,46,1461,46,globalc,3);f.text(1474,46,'108 对等权平均',21,globalc,'t')
    f.rect(39,189,1671,242,ink)
    for x,t in [(150,'头与峰距'),(548,'近处放大    /    0–16'),(1265,'完整窗口    /    0–512')]:f.text(x,215,t,22,'white','t','m')
    st={r['label']:r for r in read(P/'stability.csv')}
    for j,lab in enumerate(['L01Q00','L01Q01','L02Q21','L05Q18','L07Q09','L18Q00']):
        y=264+201*j
        with np.load(P/'curves_P001.npz') as a,np.load(P/'curves_mean108.npz') as b:
            v=[z[lab[:3]][int(lab[-2:])] for z in [a,b]]
        f.text(44,y+29,lab,29,ink,'b')
        f.text(44,y+72,'单对',19,local,'t');f.text(105,y+72,'d = '+str(v[0].argmax()),21,local,'b')
        f.text(44,y+107,'均值',19,globalc,'t');f.text(105,y+107,'d = '+str(v[1].argmax()),21,globalc,'b')
        if j:f.line(39,y-12,1671,y-12)
        for x0,x1,n in [(302,796,16),(912,1655,512)]:
            lo,hi=min(w[:n+1].min() for w in v),max(w[:n+1].max() for w in v)
            span=hi-lo;lo-=.06*span;hi+=.07*span
            base=10**floor(log10((hi-lo)/3));step=next(b*base for b in [1,1.5,2,2.5,3,4,5,6,8,10] if b*base>=(hi-lo)/3.4)
            X=lambda d:x0+(x1-x0)*d/n
            Y=lambda z:y+143-(z-lo)/(hi-lo)*136
            for u in range(ceil(lo/step),floor(hi/step)+1):
                f.line(x0,Y(u*step),x1,Y(u*step),'#9badb4' if u==0 else grid)
                f.text(x0-9,Y(u*step),f'{u*step:g}',16,sub,'n','r')
            ticks=[0,1,2,4,6,8,10,12,14,16] if n==16 else list(range(0,513,64))
            for t in ticks:
                f.line(X(t),y+7,X(t),y+143,'#e6b7a1' if t==1 else grid)
                f.text(X(t),y+162,t,17,gold if t==1 else sub,'b' if t==1 else 'n','m')
            for vals,c in [(v[1],globalc),(v[0],local)]:
                f.series(X(np.arange(n+1)),Y(vals[:n+1]),c,2.5 if n==16 else 1.65)
                if n==16:
                    for i in range(n+1):f.dot(X(i),Y(vals[i]),4,c)
            pk=v[0].argmax()
            if pk<=n:f.dot(X(pk),Y(v[0][pk]),6.5,gold)
    f.line(39,1462,1671,1462)
    f.text(42,1496,'P001 原始距离为 1。移动横坐标时，Q、K 保持原值，只有旋转角发生变化。未加入 NoPE、缩放或 softmax。',21,sub)
    f.save('examples.png')
if __name__=='__main__':
    examples();recurrent()
    for mode,src in [('P001','P001    /    engineers × software'),('mean108','108 对固定样本的等权平均'),('visible','32 行全部可见对的固定平均系数')]:atlas(mode,src)
