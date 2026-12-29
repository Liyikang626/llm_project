"""Merge the 32 aggregate records; no individual Q/K vector or token is saved."""
import csv, json
from pathlib import Path
import numpy as np
from measure import BASE, LAYERS

def read(name):
    with (BASE.parent/'data'/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def combine():
    validation=read('validation_rows.csv')
    digest=json.loads((BASE.parent/'data/metadata.json').read_text())['sha256']
    assert len(validation)==32
    total=np.zeros((15,24,513,17))
    top=np.zeros((15,24,11))
    rows=[]
    for j,r in enumerate(validation):
        with np.load(BASE/'rows'/f'{j:02d}.npz',allow_pickle=False) as z:
            assert str(z['sha'])==digest and str(z['source'])==r['source']
            assert int(z['index'])==int(r['row']) and int(r['order'])==j
            d=z['dist']; q=z['query']
        assert np.all(d[:,:,0,0]==int(r['input_tokens']))
        assert np.all(d[:,:,:,0].sum(2)==int(r['local_pairs']))
        assert np.all(q[:,:,0]==int(r['input_tokens'])-int(r['n_segments']))
        assert np.all((q[:,:,1:5]>=0)&(q[:,:,1:5]<=q[:,:,0:1]))
        assert np.isfinite(d).all() and np.isfinite(q).all()
        np.testing.assert_allclose(d[...,2],d[...,3]+d[...,4],rtol=1e-9,atol=1e-6)
        np.testing.assert_allclose(d[...,5],d[...,1]+d[...,2],rtol=1e-9,atol=1e-6)
        rows.append(np.concatenate([d.sum(2),q],axis=-1))
        total+=d
        top+=q
    assert np.all(total[:,:,:,0].sum(2)==195817384)
    assert np.all(top[:,:,0]==524288-634)
    previous=np.array([float(r['nope_sum']) for r in read('heads.csv')
                       if int(r['layer']) in LAYERS]).reshape(15,24)
    gap=np.max(abs(total[:,:,:,1].sum(2)/195817384-previous))
    print('max |N mean - previous|',gap,flush=True)
    assert gap<1e-4
    np.savez_compressed(BASE/'aggregates.npz',dist=total,query=top,row_totals=rows,
                        layers=LAYERS,sha=digest)
    print('pairs per head',total[0,0,:,0].sum(),'query positions with multiple keys',top[0,0,0])

if __name__=='__main__':combine()
