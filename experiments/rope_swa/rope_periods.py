"""Render one crosswalk for the frequency grids in the 0.1B measurements."""
from pathlib import Path
import csv, math, json
from PIL import Image, ImageDraw
from render_layers import font
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
models=json.loads((DATA/'metadata.json').read_text())['models']
base=models['full']['args']['rope_theta']
W,L=512,models['full']['training']['seq_len']
assert base==100000 and L==16384
for name,m in models.items():
    assert m['args']['rope_theta']==base and m['args']['rope_dim']==(128 if name=='full' else 32)
grid=[(j,j//4 if j%4==0 else '',base**(-j/64)) for j in range(64)]
table=[(j,i,t,math.tau/t,W*t/math.tau,L*t/math.tau) for j,i,t in grid]
with (DATA/'summary.csv').open(newline='') as f:
    raw=list(csv.DictReader(f))
assert len(raw)==6912
for r in raw:
    i=int(r['i'])
    row=table[i if r['model']=='full' else 4*i]
    assert float(r['theta'])==row[2] and math.isclose(float(r['period']),row[3],rel_tol=1e-14)
with (DATA/'rope_periods.csv').open('w',encoding='utf-8-sig',newline='') as f:
    out=csv.writer(f)
    out.writerow(['Full i','Partial i','θᵢ (rad/token)','周期 Tᵢ (token)','SWA 周期数 (512/Tᵢ)','全上下文周期数 (16384/Tᵢ)'])
    out.writerows(table)
# Shared frequencies and the half-cycle example use distinct treatments.
ink,muted,teal,blue='#162e40','#465e72','#006b61','#354f9a'
width=1810
x=[50,235,455,835,1140,1430,1760]
top=304
rh=51
bottom=top+rh*64
img=Image.new('RGB',(width,bottom+156),'white')
d=ImageDraw.Draw(img)
def txt(px,py,s,face='cn',size=34,color=ink,side='l'):
    ft=font(face,size)
    if side=='r': px-=round(ft.getlength(s))
    elif side=='c': px-=round(ft.getlength(s)/2)
    ref='国' if face in ('cn','bold') else '0'
    _,u,_,v=ft.getbbox(ref)
    d.text((px,py-(u+v)//2),s,fill=color,font=ft)
d.rectangle((50,21,920,28),teal)
d.rectangle((921,21,1760,28),blue)
txt(50,84,'RoPE 频率与周期对照表','bold',57)
txt(1760,85,'0.1B    /    Partial 32    ·    Full 128    /    Base 100,000','title',32,muted,'r')
txt(50,153,'θᵢ = 100000^(−i/F)       Tᵢ = 2π/θᵢ','symbol',32,ink)
txt(1760,153,'Full 取 F = 64，Partial 取 F = 16。浅绿色为共有频率，橙色为重点行。','cn',29,muted,'r')
heads=[('Full','i'),('Partial','i'),('角频率 θᵢ','rad / token'),('周期 Tᵢ','token'),('SWA 周期数','512 / Tᵢ'),('全上下文周期数','16,384 / Tᵢ')]
for j,(k,unit) in enumerate(heads):
    c=(x[j]+x[j+1])//2
    d.rectangle((x[j],195,x[j+1]-1,top-1),fill=blue if j==0 else teal if j==1 else ink)
    if j in (2,3):
        caption,formula=k.split(' ')
        center=c+(font('bold',33).getlength(caption)-font('symbol',33).getlength(formula))/2
        txt(center-8,226,caption,'bold',33,'white','r')
        txt(center+8,226,formula,'symbol',33,'white')
    else:
        txt(c,226,k,'bold' if j>=2 else 'heavy',33,'white','c')
    txt(c,272,unit,'num',28,'#e1edf4','c')
for j,i,th,T,sw,full in table:
    y=top+rh*j
    bg='#ffebcf' if j==28 else '#e1f4ee' if i!='' else ('#f6f8fb' if j%2==0 else '#ffffff')
    d.rectangle((50,y,1759,y+rh-1),fill=bg)
    if i!='':
        d.rectangle((50,y,57,y+rh-1),fill='#b45309' if j==28 else teal)
    def rounds(v):
        return f'{v:,.{max(4,5-math.floor(math.log10(v)))}f}'
    data=[str(j),str(i) if i!='' else '—',f'{th:.9f}',f'{T:,.3f}',rounds(sw),rounds(full)]
    for k,s in enumerate(data):
        col=('#93430a' if j==28 else blue if k==0 else (teal if i!='' else '#91a2b1') if k==1 else ink)
        ft='symbol' if j==28 or (k==1 and i!='') else 'num'
        assert font(ft,34).getlength(s)<x[k+1]-x[k]-22,(k,s)
        txt((x[k]+x[k+1])//2 if k<2 else x[k+1]-26,y+rh//2,s,ft,34,col,'c' if k<2 else 'r')
d.line((50,bottom,1760,bottom),fill=ink,width=3)
txt(50,bottom+43,'编号从 0 开始。Partial 的第 i 项与 Full 的第 4i 项同频。横线表示 Partial 没有对应频率。','cn',30,ink)
txt(50,bottom+98,'周期数按标称长度计算，保留不足一圈的部分。16,384 个连续位置从首到尾实际相隔 16,383 步。','cn',30,muted)
img.save(ROOT/'figures'/'rope_periods.png',dpi=(200,200))
print("64 rows verified against summary.csv",table[28])
