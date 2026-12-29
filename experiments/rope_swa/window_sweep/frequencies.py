"""Recompute both per-frequency datasets from 32-row raw moment archives."""
import hashlib,json
import numpy as np
from predictions import P,WINDOWS,THETA,SWA,tab
from validate import read,load_eval,load_run,CONTROL_SHA

REF = P/'reference/partial47172.npz'
LAYERS = np.array(SWA)-1
def digest(file):
    return hashlib.sha256((P/file).read_bytes()).hexdigest()

def unpack(file):
    with np.load(file,allow_pickle=False) as z:
        meta=json.loads(z['metadata'].item())
        arrays={k:z[k] for k in z if k!='metadata'}
    return meta,arrays

def checkmeta(w,m,check_run):
    assert m['full_layer']==4 and m['local_max_distance']==w and m['steps']==3815
    assert m['qk_precision']=='FP32' and m['aggregation_precision']=='FP64' and not m['alibi']
    assert m['rows']==read('validation_rows.csv') and m['tokens']==524288
    assert m['validation_rows_sha256']==digest('validation_rows.csv')
    assert m['measured_pairs']==[[i,i+16] for i in range(16)]
    np.testing.assert_allclose(m['frequencies'],THETA,atol=1.e-15,rtol=1.e-14)
    if w==512:
        assert m['checkpoint_sha256']==CONTROL_SHA['w512']
    if check_run:
        mm=load_eval(f'w{w}')[2]
        assert mm['validation_sha256']==m['validation_sha256']
        assert mm['checkpoint_sha256']==m['checkpoint_sha256']
        if w!=512:
            job=load_run(f'w{w}')[2]
            assert m['training']==json.loads((P/f'runs/w{w}/{job}/recipe.json').read_text())
            assert m['checkpoint'].endswith(f'/runs/w{w}/{job}/final.pt')

def collapse(sums,counts):
    assert sums.shape==(32,6,12,304) and counts.shape==(32,6,2)
    assert np.isfinite(sums).all() and (counts>0).all()
    assert (counts[:,LAYERS]==counts[:,:1]).all()
    n=counts[:,:,0].sum(0)
    assert n[3]==658159463
    q=sums.sum(0)/n[:,None,None]
    A,B,D=np.split(q[:,:,:48],3,axis=2)
    C=np.hypot(A,B)
    phi=np.arctan2(B,A)
    a=np.where(C>0,np.where(phi>0,phi,phi+2*np.pi)/THETA,np.nan)
    rho=np.divide(C,D,out=np.full_like(C,np.nan),where=D>0)
    np.testing.assert_allclose(A,q[:,:,48:64]+q[:,:,64:80],rtol=1.e-10,atol=1.e-11)
    assert np.all(D>=0) and np.all(C<=D+1.e-11)
    assert not np.any((a<=0)|(a>2*np.pi/THETA))
    np.testing.assert_allclose(C*np.cos(a*THETA),A,atol=1.e-11)
    np.testing.assert_allclose(C*np.sin(a*THETA),B,atol=1.e-11)
    return dict(C=C,a=a,rho=rho,mean_C=D,A=A,B=B),n

def rows(w,sample,pack):
    fields,n=pack
    for l,h,i in np.ndindex((6,12,16)):
        vals={k:(float(v[l,h,i]) if np.isfinite(v[l,h,i]) else '') for k,v in fields.items()}
        yield dict(window=w,sample=sample,layer=l+1,head=h,kv_head=h//3,i=i,
                   theta=THETA[i],**vals,n_pairs=int(n[l]))

def measure(w):
    m,t=unpack(P/f'amplitudes/w{w}.npz')
    checkmeta(w,m,True)
    assert m['swa_window']==w and m['common_window']==128 and m['probe_sha256']==digest('probe.py')
    visible=collapse(t['sums'],t['counts'])
    common=collapse(t['common_sums'],t['common_counts'])
    np.testing.assert_array_equal(t['sums'][:,3],t['common_sums'][:,3])
    np.testing.assert_array_equal(t['counts'][:,3],t['common_counts'][:,3])
    assert visible[1].tolist()==m['visible_pairs_per_head'] and common[1].tolist()==m['common_pairs_per_head']
    if w==128:
        np.testing.assert_array_equal(t['sums'],t['common_sums'])
    if w==512:
        m0,ref=unpack(REF)
        checkmeta(512,m0,True)
        np.testing.assert_array_equal(t['counts'],ref['counts'])
        assert m['training']==m0['training']
        # Preserve the historical estimate for the primary comparison.
        original=collapse(ref['sums'],ref['counts'])
        checks=[]
        for key,prev in original[0].items():
            cur=visible[0][key]
            delta=np.abs(prev-cur)
            checks.append(dict(quantity=key,max_abs_diff=np.max(delta),mean_abs_diff=np.mean(delta),
                               relative_l2=np.linalg.norm(prev-cur)/np.linalg.norm(prev)))
        assert np.array_equal(original[0]['C'].argmax(-1),visible[0]['C'].argmax(-1))
        tab('reference_check.csv',checks)
        visible=original
    return [*rows(w,'visible',visible),*rows(w,'common',common)],t['common_counts'],t['counts'],m

def main():
    collected=[]
    counts=[]
    prev=ref=None
    for w in WINDOWS:
        part,common,actual,metadata=measure(w)
        if ref is None:
            ref=common
        np.testing.assert_array_equal(common,ref)
        if prev is not None:
            assert np.all(prev<=actual) and np.sum(prev)<np.sum(actual)
        prev=actual
        collected.extend(part)
        for sample,pairs in [('visible',actual),('common',common)]:
            for l,(n,d) in enumerate(pairs.sum(0),1):
                counts.append(dict(window=w,sample=sample,layer=l,n_pairs=n,mean_distance=d/n))
    assert len(collected)==18432
    tab('frequencies.csv',collected)
    tab('pair_counts.csv',counts)
    print('Wrote',len(collected),'frequency rows')
if __name__=='__main__':main()
