"""Independently check all ratios against direct sums, curve coverage and the earlier 200-step table."""
from pathlib import Path
import csv, json
import numpy as np
from probe_steps import GRID,ANCHORS,HERE
def rows(name):
    with (HERE/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def match(r,z,field='nope_share'):
    ratio=z[5]/(z[4]+z[5])
    assert abs(float(r[field])-ratio)<5e-14
    if field=='nope_share':
        assert int(r['head_pairs'])==z[0]
        assert abs(float(r['mean_abs_rope'])-z[4]/z[0])<1e-10
        assert abs(float(r['mean_abs_nope'])-z[5]/z[0])<1e-10
        assert abs(float(r['rope_share'])+float(r[field])-1)<1e-14
def main():
    with np.load(HERE/'early.npz',allow_pickle=False) as archive:
        data=archive['sums']
        meta=json.loads(str(archive['metadata']))
    head=rows('heads.csv')
    layer=rows('layers.csv')
    allr=rows('steps.csv')
    reg=rows('every10.csv')
    links=rows('checkpoints.csv')
    assert [int(x['step']) for x in reg]==list(range(0,401,10))
    assert reg==[x for x in allr if x['run']=='replay' and int(x['step'])%10==0]
    assert len(head)==4032 and len(layer)==336 and len(links)==len(allr)==56
    for i,(m,mt,r,link) in enumerate(zip(data,meta,allr,links)):
        assert r['run']==mt['run'] and int(r['step'])==mt['step'] and link['sha256']==mt['sha256']
        assert np.all(m[:,:,:,0].sum(0)==np.array([195817384]*3+[658159463]+[195817384]*2)[:,None])
        for l in range(6):
            for h in range(12):
                v=head[72*i+12*l+h]
                assert int(v['step'])==mt['step'] and int(v['layer'])==l+1 and int(v['head'])==h
                match(v,m[:,l,h].sum(0))
            summed=m[:,l].sum((0,1))
            match(layer[6*i+l],summed)
            match(r,summed,f'L{l+1}_nope')
        match(r,np.delete(m,3,axis=1).sum((0,1,2)),'SWA_nope')
    earlier=[r for r in rows('../training_steps.csv') if int(r['step'])<=400]
    for a,b in zip(earlier,[x for x in allr if x['run']=='original47172' and int(x['step'])%200==0]):
        assert a['step']==b['step']
        for k in ['SWA_nope']+[f'L{l}_nope' for l in range(1,7)]:
            assert a[k]==b[k]
    assert len(earlier)==3
    print('All 4032 heads, 336 layers, 56 SWA totals, 41 regular steps and 3 previous points agree.')
if __name__=='__main__':main()
