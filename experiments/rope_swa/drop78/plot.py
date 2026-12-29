"""Generate the training comparison and the dominant-frequency distribution."""
import math
from functools import lru_cache
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from summarize import read,ROOT as R
ink='#112F42';muted='#4D6374';grid='#DFE8EE';rule='#B8C9D4'
blue,purple,teal,orange='#265B93','#735197','#006E61','#A34C0A'
C={'baseline':blue,'partial47172':purple,'drop78':teal}
name={'baseline':'原始 Partial','partial47172':'配套 Partial 47172','drop78':'移除 7、8 后重训',
      'partial47172_frozen78':'配套权重直接关闭','baseline_frozen78':'原始权重直接关闭'}
S=2
W,H=1920,1510
@lru_cache(None)
def font(s,f):
    face,ix={'cn':('Hiragino Sans GB.ttc',0),'head':('Hiragino Sans GB.ttc',2),
             'val':('Menlo.ttc',0),'bold':('Menlo.ttc',1)}[f]
    return ImageFont.truetype('/System/Library/Fonts/'+face,s*S,index=ix)
def pt(x,y):return round(x*S),round(y*S)
def rect(x,y,X,Y,c):p.rectangle([pt(x,y),pt(X,Y)],fill=c)
def text(x,y,t,size=20,c=ink,f='cn',a='lm'):
    p.text(pt(x,y),str(t),fill=c,font=font(size,f),anchor=a)
def line(x,y,X,Y,c=grid,w=1):
    p.line([pt(x,y),pt(X,Y)],fill=c,width=max(1,round(w*S)))
def heading(x,y,n,h):
    text(x,y,n,23,teal,'bold')
    text(x+46,y,h,27,ink,'head')
def marker(x,y,k,r=4):
    c=C[k]
    if k=='drop78':p.ellipse([pt(x-r,y-r),pt(x+r,y+r)],fill=c)
    elif k=='baseline':rect(x-r*.87,y-r*.87,x+r*.87,y+r*.87,c)
    else:p.polygon([pt(x+r*1.18*u,y+r*1.18*v) for u,v in [(0,-1),(1,0),(0,1),(-1,0)]],fill=c)
def delta(d):
    return f'{float(d):+.6f}'
def lossplot():
    global p
    hist=read(R/'history.csv')
    vals={r['model']:r for r in read(R/'validation.csv')}
    diff={(r['model'],r['reference']):r for r in read(R/'paired.csv') if r['source']=='all'}
    assert len(hist)==20 and len(vals)==5
    im=Image.new('RGB',(W*S,H*S),'white');p=ImageDraw.Draw(im)
    rect(0,0,W,7,teal)
    text(40,58,'0.1B   /   SWA 去掉 i = 7、8 后，验证损失如何变化？',42,ink,'head')
    text(1875,58,'3,815 步     /     每组约 20 亿 token',24,muted,'head','rm')
    text(43,116,'第 1、2、3、5、6 层保留 14 对旋转维度，100 维不旋转。保留原始频率与缩放，不加 ALiBi。第 4 层保持 16 对。',24,muted)
    line(42,161,1878,161,rule)
    heading(42,201,'01','训练期间的验证损失')
    heading(992,201,'02','重训相对两份对照的差值')
    for k,x in zip(C,[45,265,550]):
        line(x,250,x+40,250,C[k],3)
        marker(x+20,250,k,5)
        text(x+54,249,name[k],21,C[k],'head')
    text(994,249,'从第 400 步展开，纵轴为重训减对照，单位为 0.001 nats/token。',20,muted)
    for panel in (0,1):
        x0=114 if not panel else 1060
        x1=899 if not panel else 1850
        t0=200 if not panel else 400
        metrics=list(C) if not panel else ['baseline','partial47172']
        part=[r for r in hist if int(r['step'])>=t0]
        curves={k:[float(r[k]) if not panel else 1000*float(r['delta_vs_'+k]) for r in part] for k in metrics}
        if not panel:
            lo=1.95;hi=3.47;yt=[2,2.25,2.5,2.75,3,3.25]
        else:
            lo=min(-1.0,min(map(min,curves.values())));hi=max(1.,max(map(max,curves.values())))
            step=next(i for i in (.5,1,2,2.5,3,4,5,10,20,25,50,100) if (hi-lo)/i<=6.5)
            yt=[i*step for i in range(math.floor(lo/step),math.ceil(hi/step)+1)]
            lo,hi=yt[0]-step*.15,yt[-1]+step*.15
        X=lambda step:x0+(step-t0)/(3815-t0)*(x1-x0)
        Y=lambda value:636-(value-lo)/(hi-lo)*346
        for t in ([200,800,1400,2000,2600,3200,3815] if not panel else [400,1000,1600,2200,2800,3400,3815]):
            line(X(t),290,X(t),636,'#E9F0F4')
            text(X(t),666,t,19,muted,'val','mm')
        for v in yt:
            line(x0,Y(v),x1,Y(v),grid if v else '#91A7B8',1.1 if v else 2)
            text(x0-12,Y(v),f'{v:.2f}' if not panel else f'{v:g}',19,muted,'val','rm')
        for k in metrics:
            coords=[(X(int(r['step'])),Y(z)) for r,z in zip(part,curves[k])]
            p.line([pt(*pt0) for pt0 in coords],fill=C[k],width=6,joint='curve')
            for xy in coords:marker(*xy,k)
        line(x0,636,x1,636,rule)
    text(46,716,'20 次实测，横轴为训练步数。损失的单位为 nats/token。',20,muted)
    text(994,716,'第 200 步相对原始与配套模型分别为 '+delta(hist[0]['delta_vs_baseline'])+' 与 '+delta(hist[0]['delta_vs_partial47172'])+'。',20,muted)
    line(42,759,1878,759,rule)
    heading(42,807,'03','第 3815 步重载权重，在完整验证集上逐行复评')
    text(1872,806,'共 256 行   /   4,189,795 个有效目标   /   越低越好',20,muted,'cn','rm')
    rect(42,850,1878,910,ink)
    xpos=[65,485,697,922,1140,1480,1850]
    for i,v in enumerate(['模型','验证损失','ClimbMix','MegaMath','SwallowCode','相对哪份权重','损失差值']):
        text(xpos[i],880,v,22,'white','head','rm' if i else 'lm')
    order=[('baseline',None),('partial47172',None),('drop78','baseline'),('drop78','partial47172'),
           ('baseline_frozen78','baseline'),('partial47172_frozen78','partial47172')]
    for j,(k,ref) in enumerate(order):
        y=943+63*j
        bg='#E6F5F1' if k=='drop78' else '#FFF5E9' if j>=4 else '#F1F5F8'
        rect(42,y-30,1878,y+30,bg)
        text(63,y,name[k],22,C.get(k,orange),'head')
        for ix,key in enumerate(['val_loss','climbmix','megamath','swallowcode']):
            text(xpos[ix+1],y,f"{float(vals[k][key]):.6f}",23,ink,'bold' if ix==0 else 'val','rm')
        if ref:
            text(xpos[5],y,name[ref],21,C[ref],'head','rm')
            d=float(diff[k,ref]['delta'])
            text(xpos[6],y,delta(d),24,orange if d>0 else teal,'bold','rm')
        else:
            for q in xpos[-2:]:text(q,y,'—',21,muted,'cn','rm')
    text(45,1330,'绿色两行对应同一份重训权重，分别与原始 baseline、四卡配套作业 47172 比较。橙色两行仅在推理时关闭指定旋转。',21,muted)
    text(45,1375,'差值按未舍入损失计算。训练日志与重载复评在数值归约上略有差别。区间只包含验证行抽样的不确定性。',21,muted)
    ref=diff['drop78','partial47172']
    text(45,1452,'重训相对配套模型的差值为 '+delta(ref['delta'])+'，配对 95% 区间为 ['+delta(ref['low95'])+', '+delta(ref['high95'])+']。',26,teal,'head')
    im.save(R/'val_loss.png')
def peaks():
    global p
    values={(r['model'],r['layer']):r for r in read(R/'layers.csv')}
    im=Image.new('RGB',(W*S,1520*S),'white');p=ImageDraw.Draw(im)
    rect(0,0,W,7,teal)
    text(41,58,'去掉 i = 7、8 后，各头的最大振幅落在哪个频率？',40,ink,'head')
    text(43,118,'每头用所有可见位置对上的平均系数合成 C，再选最大 C 对应的 i。每层 12 个查询头，SWA 汇总 60 个头。',23,muted)
    heading(43,200,'01','五个 SWA 层合计')
    for j,(k,x) in enumerate(zip(C,[1010,1250,1580])):
        rect(x,188,x+22,210,C[k]);text(x+38,199,name[k],21,C[k],'head')
    def col(i):return 140+(i+.5)*106
    frame=555
    for tick in [0,15,30,45,60]:
        y=frame-tick*4.9
        line(134,y,1845,y,grid)
        text(117,y,tick,19,muted,'val','rm')
    for i in range(16):
        x=col(i)
        for j,k in enumerate(C):
            count=int(values[k,'SWA'][f'heads_peak_{i}'])
            X=x+(j-1)*28
            if count:
                rect(X-11,frame-4.9*count,X+11,frame,C[k])
                text(X,frame-4.9*count-16,count,19,C[k],'bold','mm')
            if k=='drop78' and i in (7,8):text(X,frame-15,'×',23,orange,'head','mm')
        text(x,584,i,20,orange if i in (7,8) else ink,'bold','mm')
    text(104,584,'i',22,muted,'bold','rm')
    line(43,640,1876,640,rule)
    heading(43,694,'02','每个局部层的头数分布')
    text(1875,695,'深色表示更多头在该频率达到最大振幅，空白表示零。',20,muted,'cn','rm')
    left=410;pitch=90
    for i in range(16):text(left+(i+.5)*pitch,752,i,20,orange if i in (7,8) else muted,'bold','mm')
    text(65,752,'层',21,muted,'head')
    text(173,752,'模型',21,muted,'head')
    for ix,layer in enumerate('12356'):
        top=780+127*ix
        text(65,top+57,'L0'+layer,23,ink,'bold')
        for j,k in enumerate(C):
            y=top+39*j
            text(173,y+18,name[k],19,C[k],'head')
            h=C[k].lstrip('#')
            rgb=[int(h[t:t+2],16) for t in (0,2,4)]
            assert sum(int(values[k,layer][f'heads_peak_{i}']) for i in range(16))==12
            for i in range(16):
                x=left+i*pitch
                v=int(values[k,layer][f'heads_peak_{i}'])
                if k=='drop78' and i in (7,8):
                    rect(x,y,x+pitch-3,y+36,'#FFF0DE')
                    text(x+pitch/2,y+18,'×',21,orange,'head','mm')
                    continue
                weight=(v/12)**.57
                rect(x,y,x+pitch-3,y+36,tuple(round(248*(1-weight)+c*weight) for c in rgb))
                if v:text(x+pitch/2,y+18,v,21,'white' if v>=5 else ink,'bold','mm')
    text(44,1466,'× 表示该频率已转入 NoPE。统计量为达到最大振幅的头数，与各个频率对损失的贡献有所区别。',22,muted)
    im.save(R/'peak_frequencies.png')
if __name__=='__main__':lossplot();peaks()
