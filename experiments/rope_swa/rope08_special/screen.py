"""Rebuild a 480-head screen from archived, local 0.8B aggregates.

Only heads with a non-7 pooled peak in a sliding-window layer are exceptions.
The source aggregates and the fixed examples overlap the pooled validation data.
NoPE shares are ratios of sums of absolute block dot products, before softmax.
"""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import csv
import json
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent/'rope08'/'data'
QK = DATA.parent/'qk_parts'
SWA = [i for i in range(1,21) if i%4]
SOURCES = {'climb':'climbmix', 'math':'megamath-web-pro', 'code':'swallowcode-v2'}
THETA = 100000.**(-np.arange(16)/16)
SHAPE = (20,24,16)


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def save(name, records):
    with (ROOT/name).open('w',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=records[0])
        out.writeheader()
        out.writerows(records)


def close(x,y,atol=1e-8):
    np.testing.assert_allclose(x,y,atol=atol,rtol=1e-10)


def polar(z,mean):
    phi=np.angle(z)
    return dict(C=abs(z),a=np.where(phi>0,phi,phi+math.tau)/THETA,rho=abs(z)/mean)


def grid(rows):
    values=np.full((*SHAPE,8),np.nan)
    for row in rows:
        l,h,i=(int(row[f]) for f in ('layer','head','i'))
        assert 1<=l<=20 and 0<=h<24 and 0<=i<16 and int(row['kv_head'])==h//6
        assert math.isclose(float(row['theta']),THETA[i],rel_tol=1e-10)
        values[l-1,h,i]=[float(row[k]) for k in ('A','B','mean_C','C','a','rho','n_pairs','theta')]
    assert len(rows)==np.prod(SHAPE) and np.isfinite(values).all()
    a,b,mean,c,peak,rho,n,_=np.moveaxis(values,-1,0)
    assert (mean>0).all() and (c>0).all() and (rho<=1+1e-10).all()
    result=polar(a+1j*b,mean)
    for k,array in [('C',c),('a',peak),('rho',rho)]:
        close(result[k],array)
    return dict(C=c,a=peak,rho=rho,A=a,B=b,mean_C=mean,n=n)


def get_inputs():
    pooled=grid(read(DATA/'rope.csv'))
    rows=read(DATA/'by_source.csv')
    parts={k:grid([r for r in rows if r['source']==src]) for k,src in SOURCES.items()}
    close(sum(z['n'] for z in parts.values()),pooled['n'])
    for key in ['A','B','mean_C']:
        close(sum(z[key]*z['n'] for z in parts.values())/pooled['n'],pooled[key])
    pairs=read(DATA/'pairs.csv')
    assert Counter(r['source'] for r in pairs)=={src:36 for src in SOURCES.values()}
    with np.load(DATA/'fixed.npz',allow_pickle=False) as fixed:
        assert fixed['pair_id'].tolist()==[r['pair_id'] for r in pairs]
        c,a,d=fixed['C'],fixed['a'],fixed['distance']
        assert c.shape==a.shape==(108,*SHAPE) and np.isfinite(a).all()
        assert d.tolist()==[int(r['distance']) for r in pairs] and d.max()<=512 and d.min()>=0
        close(fixed['theta'],THETA)
        z=c*np.exp(1j*THETA*a)
        n=fixed['nope_sum']
        r=(z*np.exp(-1j*d[:,None,None,None]*THETA)).real.sum(-1)
        close(n,fixed['qk'][...,32:].sum(-1))
        close(r,fixed['rope_dot'])
        close((r+n)/np.sqrt(128),fixed['logit'])
    fixed=polar(z.mean(0),c.mean(0))
    fn=abs(n).sum(0)/(abs(n).sum(0)+abs(r).sum(0))
    return pooled,parts,fixed,c.argmax(-1),fn,pairs


def abs_blocks():
    # The full forward-pass archive covers only SWA. Use separate fixed108
    # columns for all layers, and never infer the global abs share from E[N].
    with np.load(QK/'aggregates.npz',allow_pickle=False) as z:
        assert str(z['sha'])==json.loads((DATA/'metadata.json').read_text())['sha256']
        assert z['layers'].tolist()==SWA
        rows=z['row_totals']
        assert rows.shape==(32,15,24,28)
        close(rows.sum(0),np.concatenate((z['dist'].sum(2),z['query']),axis=-1),1e-5)
    manifest=read(DATA/'validation_rows.csv')
    assert len(manifest)==32 and all(int(row['order'])==j for j,row in enumerate(manifest))
    blocks={'all':rows.sum(0)}
    for tag,src in SOURCES.items():
        blocks[tag]=rows[[i for i,row in enumerate(manifest) if row['source']==src]].sum(0)
    return blocks


def screen():
    full,sources,fixed,individual,fn,pairs=get_inputs()
    qk=abs_blocks()
    pairsrc={tag:np.array([r['source']==src for r in pairs]) for tag,src in SOURCES.items()}
    old={(int(r['layer']),int(r['head'])):r for r in read(DATA/'peaks.csv')}
    prev={r['group']:r for r in read(QK/'by_head.csv')}
    records=[]
    for layer in range(1,21):
        local=layer in SWA
        for h in range(24):
            key=layer-1,h
            label=f'L{layer:02}Q{h:02}'
            ranked=np.argsort(-full['C'][key],kind='stable').tolist()
            p,s=ranked[:2]
            assert p==int(old[layer,h]['peak_i']) and s==int(old[layer,h]['runner_up_i'])
            assert int(old[layer,h]['C7_rank'])==ranked.index(7)+1
            top=full['C'][key][p]
            gap=top-full['C'][key][s]
            row=dict(label=label,layer=layer,head=h,kv_head=h//6,
                     attention='SWA' if local else 'Global',exception=int(local and p!=7),
                     n_pairs=int(full['n'][key][0]),peak_i=p,peak_theta=THETA[p],
                     peak_period=math.tau/THETA[p],runner_i=s,gap_C=gap,gap_frac=gap/top,
                     rank7=ranked.index(7)+1)
            for tag,i in [('peak',p),('runner',s),('i7',7)]:
                for name in ['C','a','rho','mean_C']:
                    row[f'{tag}_{name}']=full[name][key][i]
            indiv=individual[:,key[0],h]
            counts=np.bincount(indiv,minlength=16)
            row.update(source_matches=sum(int(z['C'][key].argmax()==p) for z in sources.values()),
                       fixed_matches=int(fixed['C'][key].argmax()==p),
                       fixed_same_count=int(counts[p]),fixed_same_frac=counts[p]/108,
                       fixed_mode_i='/'.join(map(str,np.flatnonzero(counts==counts.max()))),
                       fixed_mode_count=counts.max(),fixed_nope_share=fn[key])
            row['all4_match']=int(row['source_matches']==3 and row['fixed_matches'])
            for tag,z in {**sources,'fixed':fixed}.items():
                win=int(z['C'][key].argmax())
                row[tag+'_peak_i']=win
                for name in ('C','a','rho'):
                    row[tag+'_peak_'+name]=z[name][key][win]
                    row[tag+'_at_main_'+name]=z[name][key][p]
                if tag!='fixed':
                    row[tag+'_fixed_same_count']=int((indiv[pairsrc[tag]]==p).sum())
            for tag,block in qk.items():
                prefix='' if tag=='all' else tag+'_'
                share=change=None
                if local:
                    a=block[SWA.index(layer),h]
                    assert a[0]==(full if tag=='all' else sources[tag])['n'][key][0]
                    share=a[6]/(a[6]+a[7])
                    change=a[18]/a[17]
                    if tag=='all':
                        close(share,float(prev[label]['nope_share']))
                        close(change,float(prev[label]['changed_drop_N']))
                row[prefix+'nope_share']=share
                row[prefix+'changed_drop_N']=change
            records.append(row)
    assert len(records)==480 and sum(r['exception'] for r in records)==29
    return records


INK,SUB,TEAL='#162e44','#405b70','#006c62'
PALETTE={0:'#6a499d',4:'#bd541b',8:'#007c70',9:'#2a5b9f'}


@lru_cache(maxsize=64)
def font(kind,size):
    file,idx={'cn':('Hiragino Sans GB',0),'title':('Hiragino Sans GB',2),
              'num':('Menlo',0),'bold':('Menlo',1)}[kind]
    return ImageFont.truetype('/System/Library/Fonts/'+file+'.ttc',2*size,index=idx)


def render(records,exceptions):
    width,height=2040,2188
    image=Image.new('RGB',(width*2,height*2),'white')
    draw=ImageDraw.Draw(image)
    def box(x,y,w,h,color):
        draw.rectangle((2*x,2*y,2*(x+w)-1,2*(y+h)-1),fill=color)
    def text(x,y,s,k='cn',size=21,color=INK,align='l',limit=None):
        s=str(s)
        face=font(k,size)
        while limit and face.getlength(s)>2*limit and size>15:
            size-=1
            face=font(k,size)
        length=face.getlength(s)
        start=round(2*x-{'l':0,'r':length,'c':length/2}[align])
        assert 0<=start and start+length<=2*width and (not limit or length<=2*limit),s
        _,t,_,b=face.getbbox('0' if k in ('num','bold') else '国')
        draw.text((start,round(2*y-(t+b)/2)),s,font=face,fill=color)
    lookup={(r['layer'],r['head']):r for r in records}
    counts=Counter(r['peak_i'] for r in exceptions)
    check=sum(r['all4_match'] for r in exceptions)
    right=width-38
    box(38,14,width-76,6,TEAL)
    text(38,66,'0.8B Partial RoPE    /    主频不在 i = 7 的局部注意力头','title',39)
    text(right,66,'15 层 SWA    /    360 个查询头    /    窗口距离 0–512','cn',24,SUB,'r')
    text(38,124,f'每头在 16 个频率中选择合成振幅 C 最大的一项。{len(exceptions)} 个例外中，有 {check} 个在三个来源和固定样例汇总中都选中同一频率。','cn',24,SUB)
    top,left,step,rh=175,158,67,32
    box(38,top,left-42,74,INK)
    text((38+left)//2,top+37,'层 / 头','title',21,'white','c')
    for kv in range(4):
        x=left+kv*(6*step+8)
        box(x,top,6*step-2,37,INK)
        text(x+3*step,top+18,f'KV {kv}','bold',21,'white','c')
        for n in range(6):
            h=kv*6+n
            xx=x+step*n
            box(xx,top+38,step-2,36,'#e6edf3')
            text(xx+step//2,top+56,f'Q{h:02}','bold',19,SUB,'c')
            for j,l in enumerate(SWA):
                y=top+77+j*rh
                i=lookup[l,h]['peak_i']
                box(xx,y,step-2,rh-2,PALETTE.get(i,'#eff3f6'))
                text(xx+step//2,y+rh//2,i,'bold' if i!=7 else 'num',20,'white' if i!=7 else '#8294a2','c')
    box(1800,top,202,74,INK)
    text(1901,top+37,'例外头数','title',22,'white','c')
    for j,l in enumerate(SWA):
        y=top+77+j*rh
        n=sum(e['layer']==l for e in exceptions)
        box(38,y,left-42,rh-2,'#e6edf3')
        text((38+left)//2,y+rh//2,f'L{l:02}','bold',20,INK,'c')
        box(1800,y,202,rh-2,'#f1f5f7')
        if n:box(1800,y,round(202*n/24),rh-2,'#a6dfd3')
        text(1987,y+rh//2,f'{n} / 24','bold' if n else 'num',19,TEAL if n else SUB,'r')
    text(38,771,'主频编号','title',22)
    for j,i in enumerate(PALETTE):
        x=187+j*250
        box(x,750,55,40,PALETTE[i])
        text(x+27,770,i,'bold',22,'white','c')
        text(x+71,770,f'{counts[i]} 个头','cn',22,SUB)
    text(right,770,'浅灰格为 i = 7。每组六个查询头共享一个 KV 头。','cn',22,SUB,'r')
    box(38,817,width-76,2,'#d2dee7')
    text(38,862,'29 个例外的复核结果','title',31)
    text(right,862,'橙色底纹表示该子样本的主频与全量主频不一致。','cn',22,'#994924','r')
    titles=['层与头','KV','主频 i','C','a','ρ','次频 i','振幅差','差 / C','NoPE','Climb','Math','Code','108 合成','逐对同频']
    sizes=[154,75,98,139,145,124,104,149,139,145,119,116,112,158,187]
    assert sum(sizes)==width-76, sum(sizes)
    start=904
    x=38
    for name,w in zip(titles,sizes):
        box(x,start,w-1,48,INK)
        text(x+w//2,start+24,name,'title',20,'white','c',w-8)
        x+=w
    for j,r in enumerate(exceptions):
        y=start+50+j*37
        vals=[r['label'],r['kv_head'],r['peak_i'],f"{r['peak_C']:.3f}",f"{r['peak_a']:.3f}",
              f"{r['peak_rho']:.4f}",r['runner_i'],f"{r['gap_C']:.4f}",f"{r['gap_frac']:.2%}",
              f"{r['nope_share']:.2%}",r['climb_peak_i'],r['math_peak_i'],r['code_peak_i'],r['fixed_peak_i'],
              f"{r['fixed_same_count']} / 108"]
        x=38
        for k,(v,w) in enumerate(zip(vals,sizes)):
            color=INK
            bg='#ecf2f6' if j%2==0 else '#f8fafb'
            if k==2:
                bg,color=PALETTE[r['peak_i']],'white'
            elif 10<=k<=13 and v!=r['peak_i']:
                bg,color='#ffe2c8','#914313'
            elif k==14:
                bg='#e5f5f1'
                color=TEAL
            box(x,y,w-1,36,bg)
            text(x+w//2,y+18,v,'bold' if k in (0,2) else 'num',21,color,'c',w-6)
            x+=w
    text(38,2065,'振幅差为第一名与第二名的 C 之差。a 是最小严格正峰位（token），ρ 表示相位一致性。NoPE 为未旋转块绝对内积在两块绝对内积之和中的占比。','cn',21,SUB)
    text(38,2112,'Climb、Math、Code 分别为 ClimbMix、MegaMath-Web-Pro、SwallowCode-v2。108 合成先按固定样例平均正余弦系数，再取振幅最大的频率。','cn',21,SUB)
    text(38,2159,'逐对同频统计 108 对中有多少对单独选中全量主频。三来源和固定样例均取自同一验证集，不能视作独立重复实验。','cn',21,TEAL)
    image.save(ROOT/'overview.png',dpi=(192,192))


if __name__=='__main__':
    heads=screen()
    subset=[r for r in heads if r['exception']]
    save('screen.csv',heads)
    save('exceptions.csv',subset)
    print('Heads:',len(heads),'exceptions:',len(subset),'source agreement:',Counter(r['source_matches'] for r in subset))
    print('Fixed aggregated match:',sum(r['fixed_matches'] for r in subset),'all four:',sum(r['all4_match'] for r in subset))
    render(heads,subset)
