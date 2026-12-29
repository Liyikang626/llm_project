"""Analyses of actual logit scales, computed from anonymous per-head totals."""
import math, json, csv
from pathlib import Path
import numpy as np
from combine import BASE,DATA,read

def save(name,rows):
    with (BASE/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def metrics(z,q=None):
    count,x,ax,b,wins,x2,b2,d,attn,wx,wb,ww=z
    assert count>0 and min(ax,b,wins,attn,wx,wb)>=0
    item=dict(pairs=int(count),mean_distance=d/count,mean_qk=x/count,
              mean_abs_qk=ax/count,mean_abs_bias=b/count,
              bias_share=b/(ax+b),pair_bias_win=wins/count,
              larger='ALiBi' if b>ax else 'QK',
              rms_qk=math.sqrt(x2/count),rms_bias=math.sqrt(b2/count),
              weight_sum=attn,attn_abs_qk=wx/attn if attn else None,
              attn_abs_bias=wb/attn if attn else None,
              attn_bias_share=wb/(wx+wb) if wx+wb else None,
              attn_pair_bias_win=ww/attn if attn else None)
    if q is not None:
        m,change,old,new,xc,bc,total=q
        assert abs(attn-total)<1.e-5
        item.update(queries=int(total),comparable_queries=int(m),
                    top1_changed=change/m,top1_mean_d_qk=old/m,top1_mean_d_full=new/m,
                    centered_rms_qk=math.sqrt(max(0.,(x2-xc)/count)),
                    centered_rms_bias=math.sqrt(max(0.,(b2-bc)/count)),
                    attn_larger='ALiBi' if wb>wx else 'QK')
    return item

def main():
    info=json.loads((DATA/'metadata.json').read_text())
    with np.load(BASE/'aggregates.npz',allow_pickle=False) as z:
        assert str(z['sha'])==info['sha256']
        D,Q,R=z['dist'],z['queries'],z['sources']
        print('maximum logit difference',z['errors'].max())
    totals=D.sum(2)
    np.testing.assert_allclose(R.sum(0),np.concatenate([totals,Q],axis=-1),atol=1e-6,rtol=1e-9)
    slopes=np.asarray(info['slopes'])
    np.testing.assert_allclose(D[:,:,:,3],slopes[:,:,None]*D[:,:,:,7],atol=1.e-6)
    np.testing.assert_allclose(D[:,:,:,0].sum(2),np.repeat(np.array(info['visible_pairs_per_head'])[:,None],12,axis=1))
    assert np.all(Q[:,:,0]==523654) and np.all(Q[:,:,6]==524288)
    assert not Q[3,:,1].any() and not D[3,:,:,3].any()
    manifests=read('validation_rows.csv')
    names=np.array([r['source'] for r in manifests])
    heads=[];bands=[];details=[];by_src=[];cases=[];sums=[]
    for i,h in np.ndindex(6,12):
        a=dict(layer=i+1,head=h,kv_head=h//3,attention='Global' if i==3 else 'SWA',slope=slopes[i,h])
        r=metrics(totals[i,h],Q[i,h])
        heads.append({**a,**r})
        for l,b in [(0,0),(1,8),(9,32),(33,64),(65,128),(129,256),(257,512),(513,16383)]:
            if l==513 and i!=3:continue
            z=D[i,h,l:b+1].sum(0)
            bands.append({**a,'d_min':l,'d_max':b,**metrics(z),'attn_mass':z[8]/r['queries']})
        for d,v in enumerate(D[i,h]):
            if not v[0]:continue
            details.append({**a,'distance':d if d<513 else '>=513',**metrics(v),'attn_mass':v[8]/r['queries']})
        for name in np.unique(names):
            col=R[names==name,i,h,:].sum(0)
            by_src.append({**a,'source':name,**metrics(col[:12],col[12:])})
    for name,ix in [('SWA',[0,1,2,4,5])]+[(f'L{i+1:02}',[i]) for i in range(6)]:
        static=[r for r in heads if r['layer']-1 in ix]
        y=totals[ix].sum((0,1));q=Q[ix].sum((0,1))
        summary=dict(group=name,heads=len(static),
                     bias_winners=sum(r['larger']=='ALiBi' for r in static),
                     centered_bias_winners=sum(r['centered_rms_bias']>r['centered_rms_qk'] for r in static),
                     weighted_bias_winners=sum(r['attn_larger']=='ALiBi' for r in static),**metrics(y,q))
        sums.append(summary)
        for low,high in [(0,0),(1,8),(9,32),(33,64),(65,128),(129,256),(257,512),(513,16383)]:
            zs=D[ix,:,low:high+1,:].sum((0,1,2))
            if not zs[0]:continue
            wins=sum(row['larger']=='ALiBi' for row in bands if row['layer']-1 in ix and row['d_min']==low)
            cases.append(dict(group=name,d_min=low,d_max=high,bias_winners=wins,
                              **metrics(zs),attn_mass=zs[8]/q[6]))
    for fname,entries in [('heads',heads),('summary',sums),('bands',bands),('per_distance',details),
                           ('by_source',by_src),('bands_summary',cases)]:
        save(fname+'.csv',entries)
    for row in sums:print(' '.join(str(row[k]) if k=='group' else f'{row[k]:.4f}' for k in
        'group bias_winners centered_bias_winners weighted_bias_winners mean_abs_qk mean_abs_bias attn_abs_qk attn_abs_bias top1_changed'.split()))
    for h in range(12):
        sub=[r for r in heads if r['head']==h]
        print(h,round(sub[0]['mean_abs_bias'],3),[round(r['mean_abs_qk'],2) for r in sub],
              [round(r['attn_bias_share'],3) for r in sub])
    print('max weight error',abs(totals[:,:,8]-524288).max())
if __name__=='__main__':main()
