"""Describe the observed association between ALiBi initialization and dominant RoPE indices."""
import csv,statistics
from pathlib import Path
from PIL import Image,ImageDraw
from render import font,baseline,rows,INK,SUB
root=Path(__file__).resolve().parent
layers=[1,2,3,5,6]
z={}
for r in rows(root/'heads.csv'):
    if int(r['layer']) in layers:
        z[r['model'],int(r['layer']),int(r['head'])]=(int(r['peak_i']),float(r['C7']),float(r['slope']))
for r in rows(root.parent/'e_slopes/all_layers.csv'):
    if int(r['layer']) in layers:
        z['A',int(r['layer']),int(r['head'])]=(int(r['A_peak_i']),float(r['A_C7']),None)
assert len(z)==240
s=[z['D',1,h][2] for h in range(12)]
order=sorted(range(12),key=lambda h:s[h])
assert order[:5]==[7,6,5,4,3]
for h in order:
    for l in layers: assert z['D',l,h][2]==z['C',l,h][2]==s[h]
groups=['A','D','C','E']
labels=['原表 16 对','原表 16 对','原表前 8 对','原表前 8 对']
tags=['无 ALiBi','固定 ALiBi','固定 ALiBi','可学习 ALiBi']
ranked=[]
for g in groups:
    for l in layers:
        for j,h in enumerate(order):
            peak,C7,sf=z[g,l,h]
            ranked.append(dict(model=g,layer=l,head=h,kv_head=h//3,order_by_fixed_slope=j+1,
                               initial_slope=s[h] if g!='A' else '',slope=sf,peak_i=peak,C7=C7))
with (root/'slope_peaks.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=ranked[0].keys());writer.writeheader();writer.writerows(ranked)
W=2780;H=2530;im=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(im)
deep='#006158'
def box(x,y,w,h,c):d.rectangle((x,y,x+w-1,y+h-1),fill=c)
def t(x,y,value,size=32,face='cn',color=INK,anchor='c',maxw=None):
    v=str(value);f=font(face,size);w=f.getlength(v)
    if maxw:assert w<maxw,(w,v)
    u=x-{'l':0,'c':w/2,'r':w}[anchor]
    assert 0<=u and u+w<W
    d.text((round(u),round(y)-baseline(face,size)),v,font=f,fill=color)
box(0,0,W,10,deep)
t(62,75,'0.1B     /     SWA 512     /     SEED 42     /     STEP 3,815',32,'heavy',deep,'l')
t(62,169,'按 ALiBi 初始斜率排列的 RoPE 主频',67,'b',INK,'l')
t(62,256,'格内大号数字为主频编号，下面是原 i = 7 的振幅。深绿色表示 i = 7 为主频。每行覆盖同层的 12 个 Query 头。',37,'cn',SUB,'l')
left=429;dx=159;top=513;dh=459;step=86
t(65,370,'头编号',33,'b',INK,'l')
t(65,422,'固定或初始斜率',30,'cn',SUB,'l')
t(65,475,'共享 KV 头',30,'cn',SUB,'l')
t(2508,370,'主频为 7 的头数',32,'b')
t(2508,423,'按左侧 5 列与其余 7 列',27,'cn',SUB)
t(2508,475,'分别统计',27,'cn',SUB)
for j,h in enumerate(order):
    x=left+j*dx
    box(x,328,dx-4,175,'#daf0eb' if j<5 else '#edf2f7')
    t(x+dx/2-2,370,f'Q{h:02}',36,'nb',deep if j<5 else INK)
    t(x+dx/2-2,425,f'{s[h]:.6f}',27,'n',SUB)
    t(x+dx/2-2,475,f'KV{h//3}',27,'n',SUB)
for k,g in enumerate(groups):
    y=top+k*dh
    box(64,y,248,step*5-5,'#f0f4f7')
    t(188,y+100,g,78,'heavy',INK)
    t(188,y+203,labels[k],31,'b',INK)
    t(188,y+266,tags[k],29,'cn',SUB)
    counts=[]
    for hs in [order[:5],order[5:]]:
        counts.append(sum(z[g,l,h][0]==7 for l in layers for h in hs))
    t(188,y+355,f'{sum(counts)} / 60',32,'nb',deep)
    t(2508,y+74,'前 5 列',29,'cn',SUB)
    t(2508,y+150,f'{counts[0]} / 25',49,'nb',deep)
    t(2508,y+254,'后 7 列',29,'cn',SUB)
    t(2508,y+330,f'{counts[1]} / 35',49,'nb',INK)
    for a,l in enumerate(layers):
        yy=y+a*step
        t(367,yy+41,f'L{l}',32,'nb',SUB)
        for j,h in enumerate(order):
            x=left+dx*j
            p,c,sl=z[g,l,h]
            bg=deep if p==7 else '#e8f2f0' if j<5 else '#f0f3f7'
            box(x,yy,dx-4,step-5,bg)
            t(x+dx/2-2,yy+25,p,37,'nb','white' if p==7 else INK)
            t(x+dx/2-2,yy+62,f'{c:.2f}',24,'n','#d2f6ef' if p==7 else SUB)
    box(left+dx*5-4,y,4,5*step-5,'#729a9b')
box(65,2354,W-130,2,'#cfdde8')
t(65,2403,'C、D 的斜率固定。E 从同一组数值开始学习，表头列出初值。A 无 ALiBi，按相同的头编号排列以便比较。',32,'cn',INK,'l')
t(65,2468,'分界取自观察到的分布，前五列对应初始斜率不超过 1/16 的头。斜率和 KV 分组存在关联，只凭这张表无法判断因果关系。',32,'cn',SUB,'l')
im.save(root/'slope_peaks.png',compress_level=5)
