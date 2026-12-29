"""Validate the checkpoint lineage and sums before exporting scalar measurements."""
from pathlib import Path
import csv,json
import numpy as np
from measure import BASE,ROOT,JOBS

def main():
    values=[];metadata=[]
    data=ROOT/'data'/'baseline'
    with (data/'validation_rows.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==32
    for run,s in JOBS:
        folder=BASE/'rows'/f'{run}_{s:04d}'
        info=json.loads((folder/'info.json').read_text())
        assert info['step']==s and info['run']==run
        if run=='trajectory' and s:assert info['recipe']==metadata[0]['recipe']
        stats=np.stack([np.load(folder/f'{j:02}.npy',allow_pickle=False) for j in range(32)])
        assert stats.shape==(32,6,12,18) and np.isfinite(stats).all()
        for j,r in enumerate(rows):
            expected=np.full((6,1),int(r['local_pairs'])); expected[3]=int(r['global_pairs'])
            assert (stats[j,:,:,0]==expected).all()
        np.testing.assert_allclose(stats[...,1]+stats[...,2],stats[...,3],atol=1.e-5,rtol=1.e-9)
        assert np.all(stats[...,4:7]+1.e-5>=np.abs(stats[...,1:4]))
        assert np.all(stats[...,7:10]>=stats[...,10:13]-1.e-4)
        metadata.append(info);values.append(stats)
    assert len(set(i['sha256'] for i in metadata))==len(JOBS)
    with (data/'heads.csv').open() as f:
        old=np.array([float(r['nope_sum']) for r in csv.DictReader(f)]).reshape(6,12)
    orig=values[-1].sum(0)
    delta=np.max(abs(orig[...,2]/orig[...,0]-old))
    print('original endpoint max absolute NoPE discrepancy:',delta)
    assert delta<1e-5
    np.savez_compressed(BASE/'aggregates.npz',sums=np.array(values),
                        metadata=json.dumps(metadata),error=delta)
    print('verified:',len(values),'checkpoints,',len(rows),'rows each')

if __name__=='__main__':main()
