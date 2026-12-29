"""Rebuild tables without network or training hardware. Use the same aggregations as the parent report."""
import csv, json, sys
from pathlib import Path
import numpy as np
from probe_steps import HERE, ANCHORS, GRID, REUSED
sys.path.insert(0,str(HERE.parent))
from report import metrics, LOCAL

def save(name,records):
    with (HERE/name).open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)

def main():
    with np.load(HERE/'early.npz',allow_pickle=False) as z:
        data,meta,checks,manifest,job=z['sums'],json.loads(str(z['metadata'])),json.loads(str(z['checks'])),json.loads(str(z['rows'])),int(z['replay_job'])
    assert data.shape==(56,32,6,12,18)
    assert [(x['run'],x['step']) for x in meta]==[('original47172',s) for s in ANCHORS]+[('replay',s) for s in GRID]
    assert [c['step'] for c in checks]==ANCHORS
    with np.load(HERE.parent/'aggregates.npz',allow_pickle=False) as old:
        orig=old['sums']
        for s in REUSED:
            np.testing.assert_array_equal(orig[s//200],data[ANCHORS.index(s)])
    with (HERE.parent/'validation_rows.csv').open() as f:
        assert list(csv.DictReader(f))==manifest
    assert len(LOCAL)==5 and 3 not in LOCAL
    with (HERE/'schedule.csv').open() as f:
        lr={int(r['step']):r for r in csv.DictReader(f)}
    assert sorted(lr)==list(range(1,401))
    assert all(r['lr_47172']==r['lr_186027'] for r in lr.values())
    assert max(lr,key=lambda s:float(lr[s]['lr_186027']))==382
    with (HERE.parent/'trajectory_val.csv').open() as f:
        for r in csv.DictReader(f):
            if int(r['step'])<=400:
                assert r['val_loss']==lr[int(r['step'])]['val_loss_47172']
    sources=np.array([r['source'] for r in manifest])
    steps=[];layers=[];heads=[];by_source=[];summary=[];checkpoints=[];by_step={}
    for stats,info in zip(data,meta):
        a=stats.sum(0)
        assert (a[LOCAL,:,0]==195817384).all() and (a[3,:,0]==658159463).all()
        run,s=info['run'],info['step']
        jobid=47172 if run=='original47172' else job
        common=dict(run=run,job=jobid,step=s,tokens_seen=s*32*16384,lr=lr.get(s,{}).get('lr_'+str(jobid),''),
                    val_loss=lr.get(s,{}).get('val_loss_'+str(jobid),''))
        checkpoints.append({**common,'measurement':info['source'],'filename':info['file'],'sha256':info['sha256']})
        sw=metrics(a[LOCAL].sum((0,1)))
        trial=dict(**common,SWA_nope=sw['nope_share'],SWA_rope=sw['rope_share'])
        values=[]
        for l in range(6):
            labels=dict(**common,layer=l+1,attention='Global' if l==3 else 'SWA')
            v=metrics(a[l].sum(0))
            values.append(v['nope_share'])
            layers.append(dict(**labels,**v))
            trial[f'L{l+1}_nope']=v['nope_share']
            for h in range(12):
                heads.append(dict(**labels,head=h,kv_head=h//3,**metrics(a[l,h])))
        trial.update(SWA_mean_abs_rope=sw['mean_abs_rope'],SWA_mean_abs_nope=sw['mean_abs_nope'],
                     SWA_nope_square_share=sw['nope_square_share'])
        steps.append(trial)
        for group,ix in [('SWA',LOCAL),('early',[0,1,2]),('late',[4,5]),('global',[3]),('all',list(range(6)))]:
            val=metrics(a[ix].sum((0,1)))
            summary.append(dict(**common,group=group,**val))
        for src in np.unique(sources):
            b=stats[sources==src].sum(0)
            for label,ix in [('SWA',LOCAL)]+[(f'L{l+1}',[l]) for l in range(6)]:
                by_source.append(dict(**common,source=src,group=label,**metrics(b[ix].sum((0,1)))))
        by_step[(run,s)]=(trial,np.array(values),a[...,5]/(a[...,4]+a[...,5]))
    rows=[]
    for check in checks:
        s=check['step']
        orig,ol,oh=by_step[('original47172',s)]
        rep,rl,rh=by_step[('replay',s)]
        diff=(rl-ol)*100
        dhead=(rh-oh)*100
        rows.append(dict(step=s,original_nope=orig['SWA_nope'],replay_nope=rep['SWA_nope'],
                         SWA_delta_pp=100*(rep['SWA_nope']-orig['SWA_nope']),
                         SWA_max_abs_layer_pp=np.abs(diff[LOCAL]).max(),
                         SWA_max_abs_head_pp=np.abs(dhead[LOCAL]).max(),
                         **{f'L{j+1}_delta_pp':float(d) for j,d in enumerate(diff)}))
        if check['different']==0:
            np.testing.assert_array_equal(ol,rl)
            np.testing.assert_array_equal(oh,rh)
    save('steps.csv',steps)
    regular=[r for r in steps if r['run']=='replay' and r['step']%10==0]
    assert len(regular)==41
    save('every10.csv',regular)
    for name,records in [('layers',layers),('heads',heads),('by_source',by_source),('summary',summary),
                          ('comparison',rows),('weight_checks',checks),('checkpoints',checkpoints)]:
        save(name+'.csv',records)
    print('exactly verified previous steps',REUSED)
    for r in steps:
        print(r['run'],r['step'],*(f"{100*r[key]:.2f}" for key in ['SWA_nope']+[f'L{l+1}_nope' for l in range(6)]))
    for name in ('SWA_nope','L1_nope','L2_nope','L3_nope','L4_nope','L5_nope','L6_nope'):
        low=min(regular,key=lambda r:r[name])
        hi=max(regular,key=lambda r:r[name])
        delta,left,right=min((b[name]-a[name],a['step'],b['step']) for a,b in zip(regular,regular[1:]))
        print(name,'min',low['step'],round(100*low[name],3),'max',hi['step'],round(100*hi[name],3),'biggest drop',left,right,round(-100*delta,3))
    print('SWA max abs diff, pp',max(abs(r['SWA_delta_pp']) for r in rows))
    print('SWA layer max abs diff, pp',max(abs(r['SWA_max_abs_layer_pp']) for r in rows))
if __name__=='__main__':
    main()
