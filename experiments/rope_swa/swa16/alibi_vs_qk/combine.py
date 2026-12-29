"""Validate each row and store only aggregate statistics for local analysis."""
import csv, json
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
DATA=BASE.parent/'data'/'swa16_alibi'
def read(file):
    with (DATA/file).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def combine():
    info=json.loads((DATA/'metadata.json').read_text())
    v=read('validation_rows.csv')
    dist=np.zeros((6,12,514,12))
    queries=np.zeros((6,12,7))
    checks=[];stats=[];tested=0
    assert len(v)==32
    for j,r in enumerate(v):
        with np.load(BASE/'rows'/f'{j:02}.npz',allow_pickle=False) as f:
            d,q=f['dist'],f['query']
            assert np.isfinite(d).all() and np.isfinite(q).all()
            assert info['sha256']==str(f['sha']) and str(f['source'])==r['source']
            assert int(f['row'])==int(r['row']) and int(r['order'])==j
            expected=np.full((6,1),int(r['local_pairs']))
            expected[3]=int(r['global_pairs'])
            assert np.all(d[:,:,:,0].sum(2)==expected)
            assert np.all(q[:,:,0]==int(r['input_tokens'])-int(r['n_segments']))
            assert np.all(q[:,:,6]==int(r['input_tokens']))
            checks.append(float(f['err']));tested+=int(f['count'])
            dist+=d; queries+=q
            stats.append(np.concatenate([d.sum(2),q],axis=-1))
    assert tested==108
    np.testing.assert_allclose(dist[:,:,:,8].sum(2),info['tokens'],rtol=1e-10)
    assert np.all(dist[:,:,:,0].sum(2)==np.array(info['visible_pairs_per_head'])[:,None])
    raw=np.array([float(r['mean_bias']) for r in read('heads.csv')]).reshape(6,12)
    np.testing.assert_allclose(dist[:,:,:,3].sum(2)/dist[:,:,:,0].sum(2),-raw,atol=1e-9)
    np.savez_compressed(BASE/'aggregates.npz',dist=dist,queries=queries,sources=stats,
                        sha=info['sha256'],errors=checks)
    print('32 rows. 108 fixed pairs. Max logit error:',max(checks))
    print('Counts per head',dist[:,0,:,0].sum(1))
    print('Aggregate result ready.')
if __name__=='__main__':combine()
