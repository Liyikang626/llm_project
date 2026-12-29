"""Check each row against the previous manifest; regenerate the multi-seed tables offline."""
import csv,json,hashlib,math,itertools
from pathlib import Path
import numpy as np
from grid import HERE,SEEDS,JOBS,EARLY,ANCHORS,HIST
LOCAL=[0,1,2,4,5]
GROUPS=['SWA',1,2,3,4,5,6]
def read(f):
    with (HERE/f).open(encoding='utf-8-sig') as g:return list(csv.DictReader(g))
def save(f,r):
    with (HERE/f).open('w',newline='',encoding='utf-8') as out:
        w=csv.DictWriter(out,fieldnames=r[0]);w.writeheader();w.writerows(r)
def metric(v):
    n,r,k,t,ar,ak,at=v
    assert min(n,ar,ak,at)>0 and abs(r+k-t)/n<1e-7
    return dict(nope_share=ak/(ar+ak),rope_share=ar/(ar+ak),mean_abs_rope=ar/n,
                mean_abs_nope=ak/n,mean_abs_qk=at/n,mean_signed_qk=t/n,head_pairs=int(n))
def previous():
    stored={}
    for file in ['../aggregates.npz','../early10/early.npz']:
        with np.load(HERE/file,allow_pickle=False) as z:
            for m,a in zip(json.loads(str(z['metadata'])),z['sums']):
                if m['run'] not in ['original47172','trajectory'] or m['step'] not in HIST:continue
                if m['step'] in stored:np.testing.assert_array_equal(stored[m['step']][0],a[...,:7])
                stored[m['step']]=a[...,:7],m
    assert sorted(stored)==HIST
    return stored
def get(tag,seed,step,old):
    if seed==42 and tag=='historical':
        z,m=old[step]
        return z,dict(m,run=tag,seed=42)
    path=HERE/'stats'/tag/str(seed)/f'{step:04d}.npz'
    with np.load(path,allow_pickle=False) as f:
        z=f['sums'][...,:7]
        m=json.loads(str(f['metadata']))
    return z,m
def main(historical_only=False):
    manifest=read('../validation_rows.csv')
    sources=np.array([r['source'] for r in manifest])
    pairs=np.array([[int(r['global_pairs' if j==3 else 'local_pairs']) for j in range(6)] for r in manifest])
    old=previous()
    rows=[];layers=[];heads=[];checkpoints=[];by_source=[];comp=[]
    index={};infos={};series={}
    plans=[('historical',HIST)] if historical_only else [('historical',HIST),('prefix',EARLY)]
    for tag,steps in plans:
        for seed,s in itertools.product(SEEDS,steps):
            z,info=get(tag,seed,s,old)
            assert (info['run'],info['seed'],info['step'])==(tag,seed,s)
            assert info['validation']==old[0][1]['validation']
            assert info['recipe']==dict(old[0][1]['recipe'],seed=seed)
            assert info['model']=='partial'
            assert z.shape==(32,6,12,7) and np.isfinite(z).all()
            assert np.all(z[...,0]==pairs[:,:,None])
            assert np.all(z[...,4:]+1e-5>=np.abs(z[...,1:4]))
            assert np.all(z[...,4]+z[...,5]+1e-4>=z[...,6])
            np.testing.assert_allclose(z[...,1]+z[...,2],z[...,3],atol=1e-5,rtol=1e-9)
            job=int(info['file'].split('steps_')[-1].split('_')[0].split('.')[0])
            if tag=='historical':assert job==JOBS[seed]
            head=dict(run=tag,seed=seed,step=s,job=job)
            infos[tag,seed,s]=info
            checkpoints.append(dict(**head,filename=info['file'],sha256=info['sha256'],
                            method='CPU' if tag=='historical' else 'CUDA',same_weights=info.get('same_weights','')))
            y=z.sum(0)
            assert np.all(y[LOCAL,:,0]==195817384) and np.all(y[3,:,0]==658159463)
            table=dict(**head)
            for group in GROUPS:
                ix=LOCAL if group=='SWA' else [group-1]
                entry=metric(y[ix].sum((0,1)))
                key='SWA' if group=='SWA' else f'L{group}'
                table[key+'_nope']=entry['nope_share']
                item=dict(**head,layer=group,**entry)
                layers.append(item)
                series[tag,seed,s,group]=entry
                for src in np.unique(sources):
                    by_source.append(dict(**head,layer=group,source=src,**metric(z[sources==src][:,ix].sum((0,1,2)))))
            for l,h in itertools.product(range(6),range(12)):
                heads.append(dict(**head,layer=l+1,head=h,kv_head=h//3,**metric(y[l,h])))
            rows.append(table)
            index[tag,seed,s]=table
    save('steps.csv',rows);save('layers.csv',layers);save('by_source.csv',by_source)
    save('heads.csv',heads);save('checkpoints.csv',checkpoints)
    if historical_only:return
    assert len(rows)==344 and len(heads)==344*72
    for seed,s in itertools.product(SEEDS,ANCHORS):
        h=infos['historical',seed,s];p=infos['prefix',seed,s]
        assert p['original_sha256']==h['sha256']
        if s==0:assert p['same_weights']
        a,b=[index[tag,seed,s] for tag in ('historical','prefix')]
        gaps={k[:-5]+'_delta_pp':100*(b[k]-a[k]) for k in a if k.endswith('_nope')}
        comp.append(dict(seed=seed,step=s,same_weights=p['same_weights'],historical=a['SWA_nope'],prefix=b['SWA_nope'],**gaps))
    save('comparison.csv',comp)
    for name,tag,steps in [('early','prefix',list(range(0,51,2))),('transition','prefix',EARLY),('late','historical',HIST)]:
        save(name+'.csv',[index[tag,seed,s] for s in steps for seed in SEEDS])
    statistics=[]
    for tag,steps in plans:
        for s,group in itertools.product(steps,GROUPS):
            vals=[series[tag,seed,s,group]['nope_share'] for seed in SEEDS]
            statistics.append(dict(run=tag,step=s,layer=group,**{f'seed{k}':v for k,v in zip(SEEDS,vals)},
                        mean=np.mean(vals),sample_sd=np.std(vals,ddof=1),min=min(vals),max=max(vals)))
    save('across_seeds.csv',statistics)
    timing=[]
    for seed,g in itertools.product(SEEDS,GROUPS):
        eta=lambda s:series['prefix',seed,s,g]['nope_share']
        t=min(range(0,400,10),key=lambda j:eta(j+10)-eta(j))
        t0=max(range(0,51,2),key=eta)
        lo=min(EARLY,key=eta);first=next((s for s in EARLY if eta(s)<.5),None)
        more={f'step{s}':eta(s) for s in (0,50,60,70,100,200,400)}
        more.update({f'step{s}':series['historical',seed,s,g]['nope_share'] for s in (800,3815)})
        timing.append(dict(seed=seed,layer=g,peak_step_even_0_50=t0,peak_share_even_0_50=eta(t0),
           largest_drop_from=t,largest_drop_to=t+10,drop_pp=100*(eta(t)-eta(t+10)),
           first_below_half=first,min_step=lo,min_share=eta(lo),**more))
    save('turning_points.csv',timing)
    for r in timing:
        if r['layer']=='SWA':print(r)
    print('Total observations',len(rows),'SWA max gap pp',max(abs(c['SWA_delta_pp']) for c in comp))
if __name__=='__main__':
    import sys
    main('--historical' in sys.argv)
