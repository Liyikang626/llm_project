"""Visual account of previous-token and prefix-matching measurements for the 0.8B model."""
from pathlib import Path
import csv, math
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parent
def read(fn):
    with (root.parent/f'{fn}.csv').open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
rows=read('path_results')
result={r['mode']:r for r in rows if r['label']=='L06Q00'}
assert len(result)==6 and all(r['n']=='12873' for r in result.values())
ranked=sorted((r for r in rows if r['mode']=='baseline'),key=lambda r:-float(r['after']))
assert ranked[0]['label']=='L06Q00' and len(ranked)==24
with (root/'prefix_by_head.csv').open('w',newline='') as f:
    out=csv.writer(f);out.writerow(['rank','head','prefix_mass','distance_reference','prefix_top1','mask_d1','mask_d2','d1_minus_d2'])
    for n,r in enumerate(ranked):
        d={t['mode']:float(t['after']) for t in rows if t['label']==r['label']}
        out.writerow([n+1,r['label'],r['after'],r['after_matched'],r['after_top'],d['d1'],d['d2'],d['d1']-d['d2']])
pair=next(a for a in read('paired') if a['label']=='L06Q00' and a['metric']=='after' and a['first']=='d1' and a['second']=='d2')
assert math.isclose(float(pair['delta']),float(result['d1']['after'])-float(result['d2']['after']))
ink='#142e46';dark='#00665f';blue='#28559f';gray='#4a6275';warm='#a74324'
W,H=2240,1610
im=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(im)
@lru_cache(None)
def fnt(size,face):
    name,i={'cn':('Hiragino Sans GB',0),'b':('Hiragino Sans GB',2),'n':('Menlo',0),'nb':('Menlo',1)}[face]
    return ImageFont.truetype('/System/Library/Fonts/'+name+'.ttc',size,i)
def t(x,y,txt,size=36,c=ink,k='cn',align='l',limit=None):
    f=fnt(size,k);w=f.getlength(txt)
    l=x-{'l':0,'c':.5,'r':1}[align]*w
    if limit:assert w<limit,(txt,w,limit)
    assert l>=0 and l+w<W,(txt,w)
    a=f.getbbox('0' if k in ('n','nb') else '国')
    d.text((round(l),round(y-(a[1]+a[3])/2)),txt,font=f,fill=c)
def box(x,y,w,h,fill,r=0):
    d.rounded_rectangle((x,y,x+w-1,y+h-1),radius=r,fill=fill)
def arrow(start,end,y,c,delta):
    h=int(delta*1.3)
    p=[]
    for i in range(121):
        u=i/120
        p.append((start+(end-start)*u, y-4*u*(1-u)*h))
    d.line(p,fill=c,width=7)
    d.polygon([(end,y+8),(end+4,y-37),(end+34,y-12)],fill=c)
box(0,0,W,10,dark)
t(74,73,'0.8B   /   PARTIAL RoPE   /   SWA 512',32,dark,'nb')
t(74,166,'第 2 层读取前一位，能帮助第 6 层找到 B 吗？',66,ink,'b')
t(74,253,'以 A B … A 为例，箭头从查询位置指向它读取的历史位置。最后一步对 B 的预测作用仍需验证。',38,gray)
for j,(name,colo,tc) in enumerate([('第 2 层    Q20–Q23',dark,'前一位注意力'),('第 6 层    Q00',blue,'前缀匹配候选')]):
    x=72+1060*j
    box(x,320,1028,478,'#eff7f5' if j==0 else '#f0f5fc',23)
    t(x+40,380,name,39,colo,'b')
    t(x+986,380,tc,33,colo,'b','r')
    centers=[x+126,x+312,x+473,x+637,x+859]
    arrow(centers[1] if not j else centers[3],centers[0] if not j else centers[1],550,colo,68 if not j else 81)
    for r,v in enumerate(['A','B','…','A','?']):
        xx=centers[r]
        if r!=2:
            active=r==(0 if not j else 1)
            box(xx-66,563,132,100,colo if active else 'white',13)
        t(xx,613,v,56,'white' if r==(0 if not j else 1) else ink,'nb','c')
    t(x+40,736,'B 的表示可以带上前一个 A 的信息。' if not j else '当前 A 可以找到历史上紧跟 A 的 B。',37,ink,'cn')
t(73,891,'第 6 层 Q00 对「前一位等于当前 token」的历史位置分配了多少注意力？',46,ink,'b')
t(73,968,'只改变第 2 层 Q20–Q23，再重算第 6 层。每组使用相同的 12 段验证文本、12,873 个查询。',34,gray)
for j,(label,m,k,c) in enumerate([('原模型','baseline','after',blue),('只屏蔽距离 1 的位置','d1','after',warm),('只屏蔽距离 2 的位置','d2','after',dark),('仅保留距离分布的参考值','baseline','after_matched','#74899c')]):
    y=1067+84*j
    v=float(result[m][k])
    t(74,y,label,35,ink,'cn')
    box(582,y-20,1310,40,'#edf1f5',7)
    box(582,y-20,round(1310*v/.4),40,c,7)
    t(2155,y,f'{v:.2%}',42,c,'nb','r')
box(73,1399,W-146,3,'#d3dfe8')
t(73,1467,'屏蔽距离 1 相较于屏蔽距离 2，前缀匹配注意力降低 %.2f 个百分点，12 段均下降。'%(-100*float(pair['delta'])),38,ink,'b')
t(73,1545,'这支持第 2 层参与下游匹配。中间层也会传递信息，尚未确认第 6 层通过哪条路径读取它，或是否提高了 B 的预测分数。',31,gray)
im.save(root/'induction.png')
