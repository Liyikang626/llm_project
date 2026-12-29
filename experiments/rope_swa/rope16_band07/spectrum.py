"""Compare SWA peaks in physical-frequency coordinates and plot A/I measurements.
Requires Python 3, NumPy, Pillow and standard macOS fonts.
"""
import csv, math, hashlib, json
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageColor

root=Path(__file__).resolve().parent
bias=root.parent/'bias_swa'
local=[0,1,2,4,5]
col={'A':'#5551a4','I':'#006f65','E':'#056356','D':'#5b3b95','C':'#185d96'}
ink,sub,light,muted='#19334a','#47647d','#e1e9ee','#f0f4f7'
title={'A':'原始频率，16 对','I':'加密频率，16 对','E':'可学习 ALiBi，8 对','D':'固定 ALiBi，16 对','C':'固定 ALiBi，8 对'}
@lru_cache(None)
def ff(s,kind):
    name,ind={'cn':('Hiragino Sans GB',0),'b':('Hiragino Sans GB',2),'n':('Menlo',0),'nb':('Menlo',1)}[kind]
    return ImageFont.truetype('/System/Library/Fonts/'+name+'.ttc',s,ind)
def blend(color,f):
    return tuple(round(255+(v-255)*f) for v in ImageColor.getrgb(color))
class Sheet:
    def __init__(self,w,h):
        self.im=Image.new('RGB',(w,h),'white')
        self.d=ImageDraw.Draw(self.im)
    def box(self,x,y,w,h,c):self.d.rectangle((x,y,x+w-1,y+h-1),fill=c)
    def text(self,x,y,s,size=32,c=ink,k='cn',align='l',maxw=None):
        s=str(s); f=ff(size,k);w=f.getlength(s)
        if maxw and w>maxw:raise ValueError((s,w,maxw))
        left=x-w*{'l':0,'r':1,'c':.5}[align]
        if left<0 or left+w>self.im.width:raise ValueError((s,left,w,self.im.width))
        b=f.getbbox('中' if k in ('cn','b') else '0')
        self.d.text((round(left),round(y-(b[1]+b[3])/2)),s,font=f,fill=c)
    def save(self,f):
        f.parent.mkdir(exist_ok=True,parents=True)
        self.im.save(f,compress_level=4,dpi=(250,250))
        print(f.name,self.im.size)
def csvread(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,z):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=z[0].keys());w.writeheader();w.writerows(z)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(g):
    p=(bias/'e_slopes' if g=='A' else root/'probe' if g=='I' else bias/'top3')/'amplitudes'/f'{g}.npz'
    if g=='A':assert sha(p)=='6c113db56234b0713a83baf60b2bc982344fad498481ff05c5de28d085a71933'
    with np.load(p,allow_pickle=False) as z:
        m=json.loads(z['metadata'].item())
        if g in 'AI':
            ref=root/'reference_A/A.json' if g=='A' else root/'metrics/I/s42/I.json'
            info=json.loads(ref.read_text())
        else:info=next(r for r in csvread(bias/'top3/summary.csv') if r['model']==g)
        assert m['mode']==g and m['checkpoint_sha256']==info['checkpoint_sha256']
        assert m['tests']['dense_sums_checked'] and m['tests']['max_attention_abs_error']<1.e-4
        assert m['validation_rows_sha256']==sha(root/'probe/validation_rows.csv')
        assert m['training']['seed']==m['training']['data_seed']==42 and m['steps']==3815
        assert m['nfreq']==([8,8,8,16,8,8] if g in 'CE' else [16]*6)
        n=z['counts'].sum(axis=0)[:,0]
        np.testing.assert_array_equal(n,[195817384]*3+[658159463]+[195817384]*2)
        avg=z['sums'].sum(axis=0)/n[:,None,None]
        A,B,mean=np.split(avg[:,:,:48],3,axis=-1)
        t=np.array(m['frequencies_by_layer'])
        u=np.tile(np.arange(16,dtype=float),(6,1))
        if g=='I':u[local]*=7/15
        for l,nf in enumerate(m['nfreq']):np.testing.assert_allclose(t[l,:nf],100000**(-u[l,:nf]/16),rtol=1.e-12)
        C=np.hypot(A,B)
        assert np.all(mean>0) and np.all(C>0)
        phi=np.arctan2(B,A)
        a=np.where(phi>0,phi,phi+2*np.pi)/np.where(t[:,None,:]>0,t[:,None,:],np.nan)
        rho=C/mean
        assert np.nanmin(a)>0 and rho.max()<=1+1e-12
        return dict(C=C,rho=rho,a=a,theta=t,u=u,nf=m['nfreq'],loss=float(info['val_loss']))
def check_csv(x,g):
    source=(root/'probe/frequencies.csv' if g=='I' else bias/'top3/frequencies.csv')
    recs=[r for r in csvread(source) if r.get('sample','visible')=='visible' and r.get('model',g)==g]
    assert len(recs)==12*sum(x['nf'])
    for r in recs:
        l,h,j=int(r['layer'])-1,int(r['head']),int(r['i'])
        for k in ('C','a','rho'):
            assert math.isclose(float(r[k]),x[k][l,h,j],rel_tol=1e-10,abs_tol=1e-9)
def table(allx):
    hist=[];layer=[];peaks=[]
    for g,x in allx.items():
        P=15 if g=='I' else 7
        for ls in [[l] for l in local]+[local]:
            lab=ls[0]+1 if len(ls)==1 else 'SWA'
            nf=x['nf'][0];c=x['C'][ls,:,:nf].reshape(-1,nf);p=c.argmax(-1);h=np.bincount(p,minlength=nf)
            stats=dict(group=g,layer=lab,heads=len(p),target_slot=P,peak_at_theta7=int(h[P]),
                       median_C_at_theta7=float(np.median(c[:,P])),median_rho_at_theta7=float(np.median(x['rho'][ls,:,P])),
                       median_amplitude_share=float(np.median(c[:,P]/c.sum(axis=1))),val_loss=x['loss'])
            layer.append(stats)
            if len(ls)>1:
                print(g,'dominant slots',h,'median target C',round(stats['median_C_at_theta7'],4))
                for j in range(nf):
                    hist.append(dict(group=g,slot=j,equivalent_i=x['u'][0,j],theta=x['theta'][0,j],W_theta=512*x['theta'][0,j],
                                     peak_heads=h[j],median_C=np.median(c[:,j]),median_rho=np.median(x['rho'][local,:,j])))
                continue
            l=ls[0]
            for q,j in enumerate(p):
                peaks.append(dict(group=g,layer=l+1,head=q,kv_head=q//3,slot=j,equivalent_i=x['u'][l,j],theta=x['theta'][l,j],
                                  C=c[q,j],a=x['a'][l,q,j],rho=x['rho'][l,q,j],target_slot=P,C_at_theta7=c[q,P]))
    write(root/'swa_distribution.csv',hist);write(root/'swa_summary.csv',layer);write(root/'swa_peaks.csv',peaks)
    return hist,layer
def chart(hist,layer,groups):
    W=2930;left=605;dx=121;line=240;Y=365;H=Y+len(groups)*line+165
    q=Sheet(W,H);q.box(0,0,W,10,col['I'])
    q.text(74,68,'0.1B    /    SWA 512    /    SEED 42    /    STEP 3815',30,col['I'],'nb')
    q.text(74,158,'各组有多少个头选择同一个主频？',66,ink,'b')
    q.text(74,251,'每组 60 个局部注意力头，每个头取合成振幅最大的频率。横坐标按实际角频率对齐，虚线标记原始 i = 7。',36,sub)
    q.text(74,323,'模型及验证损失',31,sub,'b')
    q.text(2740,323,'主频为原 i = 7',30,sub,'b','c')
    for a in range(16):
        x=left+dx*a
        q.text(x,323,str(a),34,col['I'] if a==7 else sub,'nb','c')
        q.box(x-1,Y,2,line*len(groups),light)
    for y in range(Y,Y+line*len(groups)-12,22):q.box(left+7*dx-2,y,5,12,'#118273')
    for n,g in enumerate(groups):
        y=Y+line*n
        rv=[r for r in hist if r['group']==g]
        target=next(r for r in layer if r['group']==g and r['layer']=='SWA')
        q.text(75,y+81,g,65,col[g],'nb')
        q.text(151,y+80,title[g],34,col[g],'b',maxw=390)
        q.text(152,y+148,f"{target['val_loss']:.6f}",36,sub,'n')
        if g in 'CEI':
            q.box(left+int(7.48*dx),y+4,int(8.04*dx),line-10,muted)
            q.text(left+11.5*dx,y+120,'该组没有更低的旋转频率',31,sub,'cn','c')
        base=y+197
        q.box(left-53,base,round((rv[-1]['equivalent_i'])*dx)+106,2,light)
        for r in rv:
            b=int(r['peak_heads']);x=round(left+dx*r['equivalent_i'])
            hh=round(2.48*b);w=38 if g=='I' else 60
            if b:
                q.box(x-w//2,base-hh,w,max(2,hh),col[g])
                q.box(x-22,base-hh-44,44,40,'white')
                q.text(x,base-hh-24,b,30,col[g],'nb','c')
            else:q.d.ellipse((x-5,base-5,x+5,base+5),fill='#889eae')
        q.text(2740,y+94,f"{target['peak_at_theta7']} / 60",45,col[g],'nb','c')
        q.text(2740,y+151,f"振幅中位数 {target['median_C_at_theta7']:.2f}",28,sub,'cn','c')
        q.box(68,y+line-1,W-136,2,light)
    q.text(75,H-106,'横轴为原始频率编号 u，角频率为 100000 的 (-u/16) 次幂。I 组在 u = 0 到 7 之间对数等距放置 16 对，其余组使用整数编号。',32,ink)
    q.text(75,H-50,'右侧为原 i = 7 的主频头数及该频率在全部 60 个头中的振幅中位数。灰点表示有该频率，但没有头以它为主频。',31,sub)
    q.save(root/'swa_peaks.png')
def layerplot(data,l):
    W,H=5420,4010
    y0=334;pad=48;step=1785;row=877;w=1754
    sheet=Sheet(W,H);t=sheet.text;b=sheet.box
    b(0,0,W,10,col['I'])
    t(pad,75,'0.1B    /    SEED 42    /    STEP 3815',37,sub,'nb')
    t(W-pad,75,'每头 {:,} 个可见位置对'.format(658159463 if l==3 else 195817384),40,sub,'cn','r')
    t(pad,173,'第 {} 层    /    {}    /    A 与 I 逐头对照'.format(l+1,'全局注意力' if l==3 else 'SWA 512'),73,ink,'b')
    t(pad,271,'第 4 层均保留原表。两组所有层都不加 ALiBi。' if l==3 else 'A 组使用原表。I 组第 j 对对应原频率编号 7j / 15。两组的第 0 对同频，A 的第 7 对与 I 的第 15 对同频。',40,sub)
    for h in range(12):
        x0=pad+h%3*step;y=y0+h//3*row
        b(x0,y,140,64,ink);t(x0+70,y+32,f'Q{h:02}',36,'white','nb','c')
        b(x0,y+64,140,52,light);t(x0+70,y+90,f'KV{h//3}',29,sub,'nb','c')
        high=max(data[g]['C'][l,h].max() for g in 'AI')
        for j in range(16):
            yy=y+116+45*j
            b(x0,yy,140,45,muted if j%2 else light)
            t(x0+70,yy+23,f'j={j:2}',29,ink,'n','c')
        for m,g in enumerate('AI'):
            x=x0+140+m*807;z=data[g];c=z['C'][l,h];jmax=int(np.argmax(c))
            b(x,y,807,64,col[g])
            t(x+18,y+32,('A   原始频率' if g=='A' else ('I   原始频率' if l==3 else 'I   加密频率')),34,'white','b')
            t(x+785,y+32,f'主频 j = {jmax}',32,'white','b','r')
            ends=[236,416,629,793]
            b(x,y+64,807,52,blend(col[g],.13))
            for end,s in zip(ends,['θ','C','a','ρ']):t(x+end,y+90,s,35,col[g],'nb','r')
            for j in range(16):
                yy=y+116+45*j
                b(x,yy,807,45,blend(col[g],.12) if j==jmax else ('white' if j%2 else '#f7f9fc'))
                if j==(7 if g=='A' or l==3 else 15):b(x+6,yy+4,6,37,'#008066')
                b(x+244,yy+3,max(round(174*c[j]/high),1),39,blend(col[g],.36))
                ns=[f"{z['theta'][l,j]:.6g}",f"{c[j]:.5g}",f"{z['a'][l,h,j]:.6g}",f"{z['rho'][l,h,j]:.5f}"]
                for end,txt,width in zip(ends,ns,[222,171,208,152]):
                    t(x+end,yy+23,txt,31,col[g] if j==jmax else ink,'nb' if j==jmax else 'n','r',width)
            b(x,y+64,2,772,light)
        b(x0,y+835,w,2,light)
    t(pad,3894,'每个头的横条按两组共同的最大振幅缩放，粗体标记本组主频。绿色短线标出原表 i = 7 对应的频率。同一行表示相同坐标对，比较频率请看角频率列。',35,ink)
    t(pad,3960,'从左到右依次为角频率（弧度 / token）、合成振幅、最小严格正峰位（token）与相位一致性。振幅未除以根号 128。',34,sub)
    sheet.save(root/'figures'/f'layer_{l+1}.png')
if __name__=='__main__':
    models='AIEDC' if (root/'probe/amplitudes/I.npz').exists() else 'AEDC'
    data={g:load(g) for g in models}
    for g in models[1:]:check_csv(data[g],g)
    hist,layer=table(data)
    if 'I' in data:
        chart(hist,layer,models)
        for l in range(6):layerplot(data,l)
