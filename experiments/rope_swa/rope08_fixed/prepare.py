"""Prepare paired A and B values from the prior QK projection archive. No forward pass needed."""
from pathlib import Path
import numpy as np,csv,json,hashlib
P=Path(__file__).resolve().parent
D=P/'data'
def read(path):
    with path.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
if __name__=='__main__':
    orig=P.parent/'rope08';base=orig/'data';fixed=base/'fixed.npz'
    hashes={s.split('  ',1)[1]:s.split('  ',1)[0] for s in (orig/'SHA256SUMS').read_text().splitlines() if '  ' in s}
    for path in (fixed,D/'pairs.csv',D/'rope.csv',D/'metadata.json'):
        assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes['data/'+path.name]
    meta=json.loads((D/'metadata.json').read_text())
    assert meta['num_parameters']==792892928 and meta['global_layers']==[4,8,12,16,20]
    pairs=read(D/'pairs.csv');full=read(D/'rope.csv')
    with np.load(fixed) as z:
        C,a,theta,id_,dist,reference=[z[k] for k in ['C','a','theta','pair_id','distance','rope_dot']]
    assert len(full)==7680 and len(pairs)==108 and np.isfinite(C).all()
    assert list(id_)==[v['pair_id'] for v in pairs]==[f'P{i:03d}' for i in range(1,109)]
    np.testing.assert_array_equal(dist,[int(v['distance']) for v in pairs])
    np.testing.assert_allclose(theta,100000.**(-np.arange(16)/16),rtol=1e-14)
    A=np.full((110,20,24,16),np.nan);B=A.copy()
    phase=np.nan_to_num(a)*theta
    A[:108]=C*np.cos(phase);B[:108]=C*np.sin(phase)
    for v in (A,B): v[108]=v[:108].mean(0)
    for r in full:
        l,h,i=int(r['layer'])-1,int(r['head']),int(r['i'])
        assert h//6==int(r['kv_head']) and np.isnan(A[109,l,h,i])
        A[109,l,h,i]=float(r['A']);B[109,l,h,i]=float(r['B'])
        assert np.isclose(np.hypot(A[109,l,h,i],B[109,l,h,i]),float(r['C']))
    assert np.isfinite(A).all() and np.isfinite(B).all()
    d=dist[:,None,None,None]*theta
    err=np.max(np.abs((A[:108]*np.cos(d)+B[:108]*np.sin(d)).sum(-1)-reference))
    assert err<1.e-9
    np.savez_compressed(D/'coeff.npz',A=A,B=B,theta=theta,labels=np.r_[id_,['mean108','visible']],original_distance=dist,reference=reference)
    print('shape',A.shape,'max error',err,'prior qk check',meta.get('max_abs_dot_error'))
