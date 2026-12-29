"""Post-hoc score calculation. Does not retrain, change a checkpoint or run inference."""
import csv, math, collections
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
here=Path(__file__).resolve().parent
base=here.parents[1]
def read(name):
    with (base/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,batch):
    with (here/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(batch[0]));w.writeheader();w.writerows(batch)
ph=[];summary=[];lines={};stats=[]
w=100000.**(-np.arange(16)/16)
x=np.arange(65536)[:,None]*w
cc=np.cos(x).reshape(64,1024,16).mean(axis=1)
ss=np.sin(x).reshape(64,1024,16).mean(axis=1)
for name,fn,tag in [('0.8B','rope08/data/rope.csv','partial08'),('0.1B','data/summary.csv','baseline')]:
    z=sorted((r for r in read(fn) if r['model']==tag and int(r['layer'])%4==0),key=lambda r:tuple(map(int,[r['layer'],r['head'],r['i']])))
    vec=lambda k:np.array([float(r[k]) for r in z]).reshape(-1,16)
    A,B,C=vec('A'),vec('B'),vec('C');np.testing.assert_allclose(C,np.hypot(A,B),atol=1.e-10)
    assert len(C)==(120 if name=='0.8B' else 12)
    for mask in [(),(11,),(12,),(11,12)]:
        key='original' if not mask else 'stop_'+'_'.join(map(str,mask))
        c,s=cc.copy(),ss.copy()
        if mask:c[:,mask]=1.;s[:,mask]=0.
        ys=(A[:,None,:]*c+B[:,None,:]*s).sum(-1)/math.sqrt(128)
        if not mask:
            prev=read('rope_long_context/scores.csv')
            for r in prev:
                if r['stat']=='bin' and r['model']==name:
                    assert np.isclose(ys[:,int(r['d_min'])//1024].mean(),float(r['all16']),atol=1.e-10)
        score=ys.mean(axis=0);lines[name,key]=score
        for j,v in enumerate(score):
            summary.append(dict(model=name,variant=key,d_lo=j*1024,d_hi=(j+1)*1024-1,avg_logit=v,relative_to_first_bin=v-score[0]))
        masked=C.copy()
        if mask:masked[:,mask]=0
        for h,r in enumerate(z[::16]):
            ph.append(dict(model=name,variant=key,layer=r['layer'],head=r['head'],peak_original=C[h].argmax(),peak_remaining=masked[h].argmax(),C13=C[h,13],a13=z[h*16+13]["a"],rho13=z[h*16+13]['rho'],near=ys[h,0],end16=ys[h,15],end32=ys[h,31],end64=ys[h,63]))
        print(name,key,collections.Counter(int(v) for v in masked.argmax(-1)),score[[0,15,31,63]],(ys[:,31]>ys[:,15]).sum())
for tag in ('partial47172','drop78'):
    sw=[r for r in read('drop78/frequencies.csv') if r['model']==tag and r['layer']!='4' and r['i'] not in ('7','8')]
    grp=collections.defaultdict(dict)
    for r in sw:grp[(r['layer'],r['head'])][int(r['i'])]=float(r['C'])
    assert len(grp)==60
    for (l,h),v in grp.items():stats.append(dict(model=tag,layer=l,head=h,peak_excluding_7_8=max(v,key=v.get),C9=v[9]))
    print(tag,sum(max(v,key=v.get)==9 for v in grp.values()),np.median([v[9] for v in grp.values()]))
write('scores.csv',summary);write('heads.csv',ph);write('swa_reference.csv',stats)
im=Image.new('RGB',(2400,1460),'white');g=ImageDraw.Draw(im)
ink='#132f46';sub='#4c6576';teal='#006f65';blue='#355dba';orange='#ad4d25'
def label(x,y,t,sz=32,c=ink,b=False,anchor='l'):
    f=ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',sz,2 if b else 0)
    box=f.getbbox(t);x-=int(f.getlength(t)*dict(l=0,c=.5,r=1)[anchor]);assert x>=0 and x+f.getlength(t)<2400
    g.text((x,y-(box[1]+box[3])//2),t,fill=c,font=f)
def line(x0,y0,x1,y1,c,width=2):g.line((x0,y0,x1,y1),fill=c,width=width)
line(0,5,2400,5,teal,11)
label(70,72,'0.8B   /   120 个全局头   /   固定系数扫距',32,teal,True)
label(70,166,'停转 i = 11、12 后，分数怎样变化？',66,ink,True)
label(70,250,'左图来自现有模型的平均系数。右图用同一频率、同一振幅和两种假设相位，展示重训后可能出现的差异。',36,sub)
for idx in range(2):
    left=160+idx*1162;right=left+969;top=538;bottom=1136
    if not idx:
        names=['原始 16 对','停转 11、12，四维归入 NoPE']
        title='现有模型   /   相对最近 1K 的分数差'
        a1=lines['0.8B','original'];a2=lines['0.8B','stop_11_12'];values=[a1-a1[0],a2-a2[0]]
        xx=np.arange(64)+.5
        ymin,ymax=-4,1
    else:
        title='相位示例   /   i = 13 单项，振幅为 1'
        names=['cos(θd)','－sin(θd)']
        xx=np.linspace(0,64,1201);u=xx*1024*w[13];values=[np.cos(u),-np.sin(u)]
        ymin,ymax=-1.2,1.2
    label(left-84,365,title,42,ink,True)
    for j,c in enumerate([blue,teal]):
        pos=left-84+355*j
        line(pos,455,pos+56,455,c,9);label(pos+74,455,names[j],32,c,True)
    X=lambda q:round(left+(right-left)*q/64);Y=lambda q:round(bottom-(bottom-top)*(q-ymin)/(ymax-ymin))
    g.rectangle((left,top,X(16),bottom),fill='#e9f5f3');g.rectangle((X(16),top,right,bottom),fill='#fff5ea')
    for val in ([-4,-3,-2,-1,0,1] if not idx else [-1,-.5,0,.5,1]):
        line(left,Y(val),right,Y(val),'#adbdc7' if val==0 else '#d8e2e8',3 if val==0 else 2)
        label(left-17,Y(val),str(val),27,sub,anchor='r')
    for tick in [0,8,16,24,32,40,48,56,64]:
        line(X(tick),top,X(tick),bottom,'#c68254' if tick==16 else '#dce3e7',3 if tick==16 else 1)
        label(X(tick),bottom+39,str(tick)+('K' if tick else ''),26,sub,anchor='c')
    label(X(8),507,'训练长度内',26,teal,True,'c');label(X(40),507,'数学外推',26,orange,True,'c')
    for k,arr in enumerate(values):
        color=[blue,teal][k];g.line([(X(q),Y(z)) for q,z in zip(xx,arr)],fill=color,width=7,joint='curve')
        for j in ([15,31,63] if not idx else [int(np.argmin(arr))]):
            u0,v0=X(xx[j]),Y(arr[j]);g.ellipse((u0-11,v0-11,u0+11,v0+11),fill=color,outline='white',width=3)
            if idx:label(u0,v0-79,'36,279' if k==0 else '18,139',30,color,True,'c')
    label((left+right)//2,1244,'相对距离 d（token）',31,sub,anchor='c')
line(70,1307,2330,1307,'#c4d4da')
label(70,1360,'左图各点是 1,024 个连续距离的分箱均值，除以根号 128，再减去本曲线第一箱的分数。标记点对应 16K、32K、64K 末段。',32,ink)
label(70,1415,'停转时保留该对的普通点积。没有重算隐状态、softmax 或长文损失。右图标记首次谷底，两条示例曲线在训练长度内都递减。',31,sub)
im.save(here/'comparison.png')
