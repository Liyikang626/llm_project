"""Offline reporting for the saved anonymous 32-row summaries."""
import csv,json,math
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
LOCAL=[0,1,2,4,5]
STEPS=list(range(0,3801,200))+[3815]
def load(fn):
    with (BASE/fn).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def save(fn,rows):
    with (BASE/fn).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def metrics(v):
    n,r,k,x,ar,ak,ax,rr,kk,xx,cr,ck,cx,pre,apre,pp,a7,dist=v
    assert min(n,ar,ak,ax,rr-cr,kk-ck,xx-cx)>0
    assert abs((r+k-x)/n)<1e-7
    gc=lambda z:np.sqrt(z/n)
    return dict(head_pairs=int(n),rope_share=ar/(ar+ak),nope_share=ak/(ar+ak),
                mean_abs_rope=ar/n,mean_abs_nope=ak/n,mean_rope=r/n,mean_nope=k/n,
                mean_qk=x/n,mean_abs_qk=ax/n,rms_qk=gc(xx),mean_scaled=x/n/np.sqrt(128),
                mean_abs_scaled=ax/n/np.sqrt(128),std_scaled=np.sqrt(xx/n-(x/n)**2)/np.sqrt(128),
                pre_mean_scaled=pre/n/np.sqrt(128),pre_mean_abs_scaled=apre/n/np.sqrt(128),
                pre_std_scaled=np.sqrt(pp/n-(pre/n)**2)/np.sqrt(128),
                rms_rope=gc(rr),rms_nope=gc(kk),nope_square_share=kk/(rr+kk),
                centered_rms_rope=gc(rr-cr),centered_rms_nope=gc(kk-ck),centered_rms_total=gc(xx-cx),
                centered_rms_share=gc(kk-ck)/(gc(rr-cr)+gc(kk-ck)),
                mean_abs_plane7=a7/n,mean_distance=dist/n)

def report():
    with np.load(BASE/'aggregates.npz',allow_pickle=False) as f:
        data=f['sums'];meta=json.loads(str(f['metadata']))
        print('Baseline vs previous max |NoPE mean discrepancy|',float(f['error']))
    assert [r['step'] for r in meta]==STEPS+[3815]
    assert [r['run'] for r in meta]==['trajectory']*len(STEPS)+['baseline_final']
    assert data.shape==(22,32,6,12,18)
    sources=np.array([r['source'] for r in load('validation_rows.csv')])
    val={tag:{int(r['step']):float(r['val_loss']) for r in load(file)} for tag,file in
         [('trajectory','trajectory_val.csv'),('baseline_final','original_val.csv')]}
    assert sorted(val['trajectory'])==STEPS[1:]
    layers=[];heads=[];by_source=[];summary=[];checkpoints=[];matrix=[]
    for m,info in zip(data,meta):
        allsum=m.sum(0)
        assert (allsum[LOCAL,:,0]==195817384).all() and (allsum[3,:,0]==658159463).all()
        tag=info['run'];step=info['step']
        header=dict(run=tag,step=step,tokens_seen=step*32*16384,val_loss=val[tag].get(step))
        checkpoints.append({**header,'filename':info['file'],'sha256':info['sha256']})
        table={**header}
        for l in range(6):
            lab=dict(layer=l+1,attention='SWA' if l in LOCAL else 'Global')
            entry=metrics(allsum[l].sum(0))
            layers.append({**header,**lab,**entry})
            table['L'+str(l+1)+'_nope']=entry['nope_share']
            for h in range(12):
                heads.append({**header,**lab,'head':h,'kv_head':h//3,**metrics(allsum[l,h])})
            for src in np.unique(sources):
                by_source.append({**header,**lab,'source':src,**metrics(m[sources==src,l].sum((0,1)))})
        for group,ix in [('SWA',LOCAL),('early',[0,1,2]),('late',[4,5]),('global',[3]),('all',[0,1,2,3,4,5])]:
            entry=metrics(allsum[ix].sum((0,1)))
            summary.append({**header,'group':group,**entry})
            table[group+'_nope']=entry['nope_share']
        matrix.append(table)
        print(tag,step,' '.join(f'{100*table[f"L{l+1}_nope"]:.2f}' for l in range(6)),f"SWA {table['SWA_nope']:.3%}")
    for file,rows in [('checkpoints',checkpoints),('layers',layers),('heads',heads),
                      ('by_source',by_source),('summary',summary),('training_steps',matrix)]:
        save(file+'.csv',rows)
    print('Initialization')
    for x in [e for e in summary if e['step']==0]:
        print(x['group'],*(round(x[k],6) for k in ('mean_qk','mean_scaled','mean_abs_scaled','std_scaled',
                                                    'nope_share','nope_square_share')))

def peaks():
    with np.load(BASE/'peaks.npz',allow_pickle=False) as f:
        raw=f['raw'];metadata=json.loads(str(f['metadata']))
    totals=[];perhead=[]
    heads=load('heads.csv')
    alpath=BASE.parent/'swa16'/'alibi_vs_qk'/'heads.csv'
    alibi=load('../swa16/alibi_vs_qk/heads.csv') if alpath.exists() else []
    for v,info in zip(raw,metadata):
        tag=info['run'];step=info['step']
        known=[r for r in heads if r['run']==tag and int(r['step'])==step]
        for l in range(6):
            gq,gk,fixed,plane=info['bounds'][l]
            bound=info['op_norm_scaled'][l]
            assert fixed-1e-7<=bound<=plane+1e-7
            row=dict(run=tag,step=step,layer=l+1,attention='Global' if l==3 else 'SWA',
                     max_abs_gain_q=gq,max_abs_gain_k=gk,upper_no_rotation=fixed,
                     upper_all_distances=bound,sha256=info['sha'])
            for h in range(12):
                a=v[:,l,h,:]
                n,s,ab=a[:,4:].sum(0)
                ref=known or alibi
                if ref:
                    record=ref[12*l+h]
                    key='mean_abs_scaled' if known else 'mean_abs_qk'
                    np.testing.assert_allclose(float(record[key]),ab/n/math.sqrt(128),atol=3e-6)
                j=a[:,0].argmax();k=a[:,1].argmin()
                perhead.append({**row,'head':h,'max_scaled':a[j,0],'min_scaled':a[k,1],
                                'distance_at_max':int(a[j,2]),'distance_at_min':int(a[k,3]),
                                'pairs':int(n),'mean_scaled':s/n/math.sqrt(128),'mean_abs_scaled':ab/n/math.sqrt(128)})
            hh=perhead[-12:]
            peak=max(hh,key=lambda e:e['max_scaled'])
            totals.append({**row,'max_scaled':peak['max_scaled'],'max_head':peak['head'],
                           'distance_at_max':peak['distance_at_max'],'min_scaled':min(e['min_scaled'] for e in hh)})
        print(tag,step,'upper_max',max(info['op_norm_scaled']),'max',v[...,0].max(),'min',v[...,1].min())
    save('limits.csv',totals);save('limits_by_head.csv',perhead)

if __name__=='__main__':
    report()
    if (BASE/'peaks.npz').exists():peaks()
