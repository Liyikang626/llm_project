"""Plot A and I at all matched validation steps. Run after compare.py on macOS."""
from pathlib import Path
from functools import lru_cache
import csv, math
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
W, H, S = 1560, 1000, 4
ink, quiet, faint, line = '#132F45', '#465F74', '#728799', '#D7E2EA'
a, i, warm = '#5B5CA9', '#00796D', '#B24A24'
paper = Image.new('RGB', (S*W, S*H), 'white')
d = ImageDraw.Draw(paper)

def read(name):
    with (ROOT/name).open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))

@lru_cache(None)
def font(size, bold, family):
    fam, index = {'zh':('Hiragino Sans GB',2 if bold else 0),
                  'en':('Avenir Next',2 if bold else 5),
                  'num':('Menlo',1 if bold else 0)}[family]
    return ImageFont.truetype('/System/Library/Fonts/'+fam+'.ttc', size*S, index=index)

def label(x,y,value,size=20,col=ink,bold=False,align='l',family='zh'):
    if family == 'zh': value=value.replace('−','－')
    f = font(size,bold,family)
    left,top,right,bottom = d.textbbox((0,0),value,font=f)
    xx = x*S - {'l':left, 'r':right, 'c':(left+right)/2}[align]
    yy = y*S - (top+bottom)/2
    d.text((xx,yy),value,font=f,fill=col)

def box(x0,y0,x1,y1,c):
    d.rectangle((x0*S,y0*S,x1*S,y1*S),fill=c)

def stroke(x0,y0,x1,y1,c,width=1):
    d.line((x0*S,y0*S,x1*S,y1*S),fill=c,width=round(width*S))

def dot(x,y,c,r=5,hollow=False):
    d.ellipse(((x-r)*S,(y-r)*S,(x+r)*S,(y+r)*S),
              fill='white' if hollow else c,outline=c,width=2*S)

def fmt(v,n=6):
    return f'{v:+.{n}f}'.replace('-', '−') if abs(v)>1e-10 else '0'

grid = read('grid.csv')
log = [{k:float(r[k]) for k in ('step','A','I','I_minus_A')} for r in read('history.csv')]
steps = [int(r['step']) for r in log]
assert steps == (list(range(200,3801,200))+[3815])[:len(steps)]
assert len(grid)==16 and all(int(g['j'])==j and math.isclose(float(g['equivalent_i']),7*j/15)
                             for j,g in enumerate(grid))
assert all(abs(r['I']-r['A']-r['I_minus_A']) < 1e-9 for r in log)
end = steps[-1]
final = end==3815 and (ROOT/'validation.csv').is_file()
last = log[-1]
if final:
    val = next(r for r in read('validation.csv') if r['source']=='all')
    last = {k:float(val[k]) for k in ('A','I','I_minus_A','lower95','upper95')}
    assert all(abs(last[k]-log[-1][k])<1e-6 for k in ('A','I'))
nwin = sum(r['I_minus_A']<0 for r in log)

# Header and validation summary.
box(0,0,W,6,i)
label(57,58,'缩窄 RoPE 频段后，验证损失如何变化？',39,ink,True)
label(1503,58,'0.1B    /    SWA 512    /    SEED 42',20,quiet,True,'r','en')
label(58,110,'仅替换五个局部注意力层的频率表。两组均保留 16 对 RoPE 和 96 维 NoPE，均无 ALiBi。第 4 层沿用原始频率。',20,quiet)
box(56,149,1504,263,'#F1F6F8')
for x in (385,720,1056):
    stroke(x,169,x,243,'#C9D8E1',1.5)
for x,txt,value,col in [(85,'A   原始频率',f"{last['A']:.6f}",a),
                        (416,'I   加密频率',f"{last['I']:.6f}",i),
                        (752,'损失差   I − A',fmt(last['I_minus_A']),i if last['I_minus_A']<=0 else warm)]:
    label(x,181,txt,19,col,True)
    label(x,228,value,35,col,True,'l','num')
label(1085,181,(f'第 {end:,} 步复评' if final else f'截至第 {end:,} 步')+'   /   验证损失',19,quiet,True)
label(1085,228,f'{len(log)} 个验证点中，I 有 {nwin} 次更低',23,ink,True)

# Two 16-pair grids share the original frequency coordinate.
label(57,310,'16 对频率在原始坐标上的位置',26,ink,True)
label(1503,310,'原始编号 i 越大，频率越低。I 组新编号 j 对应原表的 7j / 15。',18,quiet,False,'r')
X = lambda u: 260+80*u
box(X(0)-18,346,X(7)+18,466,'#ECF7F4')
for u in range(16):
    if u<=7: stroke(X(u),370,X(u),448,'#C4D5DD',1.2)
    label(X(u),488,str(u),18,i if u==7 else quiet,u==7,'c','num')
label(57,373,'A   原始频率',21,a,True)
label(57,438,'I   加密频率',21,i,True)
label(57,488,'原始编号 i',18,quiet)
for y,k,c in [(373,'j',a),(438,'equivalent_i',i)]:
    stroke(X(0),y,X(float(grid[-1][k])),y,c,2)
    for g in grid: dot(X(float(g[k])),y,c,8)
stroke(X(7),373,X(7),438,i,1.8)
label(X(8)-30,438,f"最低角频率为 {float(grid[-1]['theta_I']):.8f} rad/token，与 A 组 i = 7 相同",18,i,True)
stroke(56,525,1504,525,line,1.5)

# Early differences are called out on the left. The right panel magnifies later differences.
label(57,569,'验证损失',26,ink,True)
for x,c,t in [(530,a,'A  原始'),(655,i,'I  加密')]:
    stroke(x-31,569,x-9,569,c,3)
    dot(x-20,569,c,4,c==a)
    label(x,569,t,18,c,True)
label(812,569,'损失差   I − A',26,ink,True)
label(1503,569,'负值表示 I 组损失更低',18,quiet,False,'r')
stroke(782,553,782,912,line)
top,bottom=619,858
x_ticks = [t for t in (200,1000,2000,3000,3815) if t<=end and (t in (200,end) or end-t>=460)]
if end not in x_ticks: x_ticks.append(end)
xl=lambda t:125+592*(t-200)/max(200,end-200)
yl=lambda z:bottom-(z-1.9)/1.55*(bottom-top)
for n in range(20,35,2):
    y=yl(n/10)
    stroke(125,y,718,y,line)
    label(109,y,f'{n/10:.1f}',16,quiet,False,'r','num')
for t in x_ticks:
    label(xl(t),883,str(t),16,quiet,False,'c','num')
for key,c in [('A',a),('I',i)]:
    pts=[(xl(r['step']),yl(r[key])) for r in log]
    for p,q in zip(pts,pts[1:]): stroke(*p,*q,c,2.7)
    for pt in pts: dot(*pt,c,4.6 if key=='A' else 2.9,key=='A')
for r in log[:2]:
    u,v = xl(r['step']),yl(r['A'])
    if u>432: u,v,side = u-25,v+18,'r'
    else: u,side = u+25,'l'
    if end==400 and r['step']==200: v-=12
    label(u,v,f"第 {int(r['step'])} 步    I − A = {fmt(r['I_minus_A'])}",17,quiet,True,side)
label(420,918,'训练步数',17,quiet,False,'c')

tail=log[2:] if len(log)>=4 else log
start = int(tail[0]['step'])
ds=[r['I_minus_A'] for r in tail]
lower=min(0,*ds)
upper=max(0,*ds)
size=max(1.e-5,upper-lower)/5
scale=10**math.floor(math.log10(size))
inc=next(c*scale for c in [1,1.5,2,2.5,3,4,5,7.5,10] if c*scale>=size)
lo,hi=math.floor(lower/inc),math.ceil(upper/inc)
if lo==hi: lo,hi=-1,1
xr=lambda t:928+537*(t-start)/max(200,end-start)
yr=lambda z:bottom-11-(z/inc-lo)/(hi-lo)*(bottom-top-22)
for t in range(lo,hi+1):
    c=quiet if t==0 else line
    y=yr(t*inc)
    stroke(928,y,1465,y,c,1.5 if t==0 else 1)
    label(912,y,fmt(t*inc,4 if inc>=.0001 else 6),16,quiet,t==0,'r','num')
ticks = [start]+[t for t in (1000,1500,2000,2500,3000,3500) if t-start>=385 and end-t>=420]
ticks = [t for n,t in enumerate(ticks) if n==0 or (t%1000==0 if end-start>=3000 else True)]
if start!=end: ticks.append(end)
for t in ticks: label(xr(t),883,str(t),16,quiet,False,'c','num')
for u,v in zip(tail,tail[1:]):
    p,q=u['I_minus_A'],v['I_minus_A']
    x0,x1=xr(u['step']),xr(v['step'])
    if p*q<0:
        xm=x0+(x1-x0)*p/(p-q)
        stroke(x0,yr(p),xm,yr(0),i if p<=0 else warm,2.6)
        stroke(xm,yr(0),x1,yr(q),i if q<=0 else warm,2.6)
    else:
        stroke(x0,yr(p),x1,yr(q),i if p+q<=0 else warm,2.6)
for r in tail:
    dz=r['I_minus_A']
    dot(xr(r['step']),yr(dz),i if dz<=0 else warm,4.2)
label(1195,918,f'训练步数（从第 {start} 步起）',17,quiet,False,'c')
stroke(56,944,1504,944,line)
if final:
    msg=(f"终点在相同的 {val['rows']} 行验证集上复评。按数据源分层、按行配对重采样，损失差的 95% 区间为 "
         f"[{fmt(last['lower95'])}, {fmt(last['upper95'])}]，未计入训练种子的变异。")
else:
    msg='训练日志的阶段性结果。每个点取同一步的验证损失，最终比较采用两组 checkpoint 在同一验证集上的复评结果。'
label(56,970,msg,17,quiet)
paper.resize((W*2,H*2), Image.Resampling.LANCZOS).save(ROOT/'comparison.png')
