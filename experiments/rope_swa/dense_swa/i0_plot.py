"""Two position scales in the earlier eight windows, using average-coefficient curves."""
import math
from collections import Counter
from validate import read
from predictions import P,tab
from plot import Image,ImageDraw,font,INK,SUB,TEAL,GRID,SCALE
import numpy as np
def main():
    r=[z for z in read('reference/window8.csv') if z['sample']=='visible' and z['layer']!='4']
    table=[]
    W=(128,256,384,512,768,1024,1536,2048)
    for w in W:
        rr=[v for v in r if int(v['window'])==w]
        g=lambda l,h:[v for v in rr if int(v['layer'])==l and int(v['head'])==h]
        peaks=Counter(int(max(g(l,h),key=lambda a:float(a['C']))['i']) for l in [1,2,3,5,6] for h in range(12))
        mode,votes=peaks.most_common(1)[0]
        x=g(2,0)
        assert [int(a['i']) for a in x]==list(range(16))
        A,B,C,theta=[np.array([float(a[k]) for a in x]) for k in ('A','B','C','theta')]
        d=np.arange(w+1)[:,None]
        f=(np.cos(theta*d)*A+np.sin(theta*d)*B)/128**.5
        t=f.sum(1)
        assert C[0]==max(float(z['C']) for z in rr if z['i']=='0')
        table.append(dict(W=w,mode=mode,votes=votes,primary=C.argmax(),C0=C[0],a0=float(x[0]['a']),rho0=float(x[0]['rho']),peak=t.argmax(),drop0=f[:,1:].sum(1).argmax(),gap0=t[1]-t[0],gap2=t[1]-t[2]))
    tab('two_scales.csv',table)
    im=Image.new('RGB',(3000,1970),'white');d=ImageDraw.Draw(im)
    def txt(x,y,word,style='cn',size=23,c=INK,anchor='lm'):
        d.text((2*x,2*y),str(word),font=font(style,size),fill=c,anchor=anchor)
    def rect(a,b,c,e,color): d.rectangle((2*a,2*b,2*c,2*e),fill=color)
    def line(a,b,c,e,color,width=1):d.line((2*a,2*b,2*c,2*e),fill=color,width=2*width)
    def dot(x,y,c):d.ellipse((2*x-12,2*y-12,2*x+12,2*y+12),fill=c,outline='white',width=2)
    blue='#305da0'
    rect(40,15,1460,20,TEAL)
    txt(40,69,'窗口扩大 16 倍，第二层 Q00 仍对准前一位','title',40)
    txt(1460,70,'0.1B   /   Partial RoPE','bold',23,TEAL,'rm')
    txt(40,125,'原始频率表，八档窗口。每档 60 个局部头，最大 C0 均出现在第 2 层 Q00。','cn',25,SUB)
    for offset,tag,cap,c in [(40,'01','所有局部头的主频众数 i',blue),(780,'02','第 2 层 Q00 的首个正峰 a0（token）',TEAL)]:
        rect(offset,180,offset+50,215,c);txt(offset+25,197,tag,'bold',21,'white','mm')
        txt(offset+67,199,cap,'title',25)
    for col,(val,lo,hi,step,c) in enumerate([('mode',4,10,1,blue),('a0',.7,1.3,.1,TEAL)]):
        xx=40+740*col
        Y=lambda y:455-205*(y-lo)/(hi-lo)
        X=lambda i:xx+86+i*78
        for y in np.linspace(lo,hi,7):
            ref=col==1 and abs(y-1)<1.e-8
            line(xx+61,Y(y),xx+662,Y(y),TEAL if ref else GRID,2 if ref else 1)
            txt(xx+48,Y(y),f'{y:.1f}' if col else str(int(y)),'digit',18,SUB,'rm')
        for i,row in enumerate(table):
            x=X(i);y=Y(row[val])
            if i:line(X(i-1),Y(table[i-1][val]),x,y,c,3)
            dot(x,y,c)
            txt(x,y-20,str(row[val]) if col==0 else f"{row[val]:.3f}",'bold',18,c,'mm')
            txt(x,481,str(row['W']),'digit',18,SUB,'mm')
        txt(xx+355,520,'窗口 W（token）','cn',20,SUB,'mm')
    xs=[97,279,438,576,717,850,1008,1175,1362]
    rect(40,560,1460,609,INK)
    for x,name in zip(xs,['窗口 W','众数票数','Q00 主频','C0','a0','ρ0','合成峰距','去掉 i = 0','对自身分差']):
        txt(x,584,name,'title',20,'white','mm')
    for i,r in enumerate(table):
        top=609+36*i
        if i%2==0:rect(40,top,1460,top+36,'#eff5f8')
        for j,(x,value) in enumerate(zip(xs,[r['W'],str(r['votes'])+'/60',r['primary'],f"{r['C0']:.2f}",f"{r['a0']:.3f}",f"{r['rho0']:.3f}",r['peak'],r['drop0'],f"{r['gap0']:+.3f}"])):
            txt(x,top+18,value,'bold' if j in [4,6] else 'digit',20,TEAL if j in [4,6] else INK,'mm')
    txt(40,927,'Q00 的合成峰距指 16 个旋转项按平均系数相加后的最高点。去掉 i = 0 列显示删除该项后的峰距。','cn',20,SUB)
    txt(40,960,'分差为前一位减当前位置，已除以 √128。曲线不含 NoPE，不能直接当作实测注意力。各档均用种子 42。','cn',20,SUB)
    im.save(P/'two_scales.png')
if __name__=='__main__':main()
