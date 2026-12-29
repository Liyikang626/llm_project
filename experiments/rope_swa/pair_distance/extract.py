"""Extract P001, P002 from a causal 96-token prefix. Write ./data.json only.

SWA gains and attention scaling are used in all model forward passes. In the
exported layers, C and N are unscaled and dot uses unit-gain rotations. P001
precedes P002 along the first axis, and Q00..Q11 run along the second axis.
"""
from pathlib import Path
import argparse
import gc
import json
import os
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SPARSE = next(root for root in (
    Path.home()/'projects/assignment-3/sparse_swa_20261228_01a2b6a6',
    HERE.parent/'sparse_swa_20261228_01a2b6a6', HERE.parent/'sparse_swa'
) if (root/'probe_sparse.py').is_file())
sys.path.insert(0,str(SPARSE))
import probe_sparse as sp

ROOT = Path.home()/'checkpoints/assignment-3'
PAIR = [dict(m=95,n=94),dict(m=95,n=8)]
M = np.array([95,95],dtype=float)[:,None,None]
KPOS = np.array([94,8],dtype=float)[:,None,None]
BASELINE_SHA = '1d47c4454d650594e918a9bd548a47c072757ccf042d5e790f2df68f1aceb384'
VAL_SHA = '9d84fe490c2c49c1fb3459dc424e4190d7b20f23b0a8869d68fcff3bd341255e'


def prefix():
    src = sp.VAL/'climbmix.bin'
    assert sp.p.digest(src)==VAL_SHA
    x = np.memmap(src,dtype='<u2',mode='r',shape=(128,16385))[0,:96].copy()
    assert x[[95,94,8]].tolist()==[23438,3061,5297]
    assert sp.p.segments(x).tolist()==[0,96]
    return x


def load(mode):
    if mode in sp.MODES:
        forward = sp.Forward(mode)
        model, info = sp.load(mode, forward)
        digest = info['checkpoint_sha256']
    else:
        forward = sp.Forward('partial47172')
        if mode=='baseline':
            file = ROOT/'baseline_0.1b_final.pt'
        else:
            assert mode=='nope'
            file = ROOT/'rope_01b/rope_0.1b_nope_seed42_3815steps_34567.pt'
            ck = torch.load(file,map_location='cpu',weights_only=True)
            r = ck['training']
            assert ck.get('rope_mode',r.get('rope_mode'))=='nope'
            assert (r['seed'],r['steps'],r['rope_dim'])==(42,3815,0)
            assert not r.get('alibi_decaying_head_ids') and not r.get('alibi_layers')
            assert not any(r.get('alibi_slopes') or [])
            del ck
            # The reference loader creates a 16-plane table even for NoPE.
            # An empty mask and nf=0 disable it in EVERY layer, including layer 4.
            forward.active = ()
            forward.mask.zero_()
            forward.nfreq = [0]*6
            forward.planes = [()]*6
        model, info = sp.p.load_checkpoint(mode,file)
        digest = info['sha256']
        if mode=='baseline':
            assert digest==BASELINE_SHA
    metrics=SPARSE/'metrics'/(mode+'.json')
    if metrics.exists():
        meta=json.loads(metrics.read_text())
        assert meta['checkpoint_sha256']==digest and meta['validation_sha256']['climbmix']==VAL_SHA
    assert len(model.layers)==6 and model.embed.weight.shape==(32801,768)
    assert all(t.dtype==torch.float32 for t in model.parameters())
    cfg=sp.model_args_01b('partial' if mode=='baseline' else sp.training_mode(mode))
    assert (cfg.head_dim,cfg.num_attention_heads,cfg.num_key_value_heads)==(128,12,4)
    assert not cfg.use_alibi and not cfg.local_linear_bias
    assert cfg.rope_dim==(0 if mode=='nope' else 32)
    if mode in sp.MODES and mode!='partial47172':
        assert cfg.local_planes==forward.active and cfg.local_divisor_squared==forward.d
    return model, forward, digest


def layer_stats(q,k,planes):
    """Directly rotate Q_m and K_n in FP64 independently of the phase calculation."""
    assert q.shape==k.shape==(2,12,128)
    assert np.isfinite(q).all() and np.isfinite(k).all()
    i=np.asarray(planes,dtype=np.int64)
    theta=100000.**(-i/16.)
    unrotated=np.ones(128,dtype=bool)
    unrotated[i]=unrotated[i+16]=False
    N=(q[...,unrotated]*k[...,unrotated]).sum(-1) if i.size else (q*k).sum(-1)
    u,v=q[...,i],q[...,i+16]
    w,z=k[...,i],k[...,i+16]
    A=u*w+v*z
    B=u*z-v*w
    C=np.hypot(A,B)
    np.testing.assert_allclose(C,np.hypot(u,v)*np.hypot(w,z),atol=1.e-12,rtol=1.e-12)
    phi=np.arctan2(B,A)
    a=np.where(phi>0,phi,phi+2*np.pi)/theta
    assert np.all((a>0)&(a<=2*np.pi/theta))
    def rotate(x,pos):
        rotated=x.copy()
        phase=np.exp(1j*pos*theta)
        y=(x[...,i]+1j*x[...,i+16])*phase
        rotated[...,i],rotated[...,i+16]=y.real,y.imag
        return rotated
    dot=(rotate(q,M)*rotate(k,KPOS)).sum(-1)
    reconstructed=N+(C*np.cos(theta*(M-KPOS-a))).sum(-1)
    error=float(np.abs(dot-reconstructed).max())
    np.testing.assert_allclose(dot,reconstructed,atol=1e-9,rtol=1e-11)
    shifts=a.astype(object)
    shifts[C==0]=None
    return dict(i=i.tolist(),C=C.tolist(),a=shifts.tolist(),N=N.tolist(),dot=dot.tolist()),error


def compare_baseline(layers):
    # Report the small floating-point difference between the original full row
    # and this shorter, causally equivalent prefix when an archive is available.
    file=sp.PREV/'data/baseline/fixed.npz'
    if not file.is_file():
        return
    with np.load(file,allow_pickle=False) as original:
        ids=[original['pair_id'].tolist().index(name) for name in ('P001','P002')]
        for key,old in [('C',original['C'][ids]),('N',original['nope_sum'][ids]),
                        ('dot',original['logit'][ids]*np.sqrt(128))]:
            new=np.stack([l[key] for l in layers],axis=1)
            print('baseline prefix vs full row',key,'max_abs',np.abs(new-old).max(),
                  'relative_l2',np.linalg.norm(new-old)/np.linalg.norm(old),flush=True)


def extract(mode,x):
    model, forward, digest=load(mode)
    # Q and K are collected before rotation and before either per-plane gain.
    # Aggregate rolling statistics are not needed for a two-position query.
    out=forward.row(model,x,PAIR,lambda *_:np.zeros((12,sp.p.WIDTH)))
    q=out['q'].astype(np.float64)
    k=out['k'].astype(np.float64).repeat(3,axis=2)
    assert q.shape==k.shape==(2,6,12,128)
    np.testing.assert_array_equal(q[0],q[1])
    layers=[]
    errors=[]
    for l,planes in enumerate(forward.planes):
        layer,err=layer_stats(q[:,l],k[:,l],planes)
        layers.append(layer)
        errors.append(err)
    if mode=='baseline':
        compare_baseline(layers)
    print(mode,'planes',forward.nfreq,'max_abs_error',max(errors),digest,flush=True)
    return dict(layers=layers,sha256=digest,max_abs_error=max(errors))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-baseline',action='store_true',help='Only process the 14 requested checkpoints')
    opt=parser.parse_args()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS',4)))
    torch.set_num_interop_threads(1)
    x=prefix()
    modes=[*sp.MODES,'nope']
    assert len(modes)==14
    if not opt.skip_baseline:
        modes.append('baseline')
    result={}
    with torch.inference_mode():
        for mode in modes:
            result[mode]=extract(mode,x)
            gc.collect()
    assert len({item['sha256'] for item in result.values()})==len(modes)
    payload=json.dumps(result,allow_nan=False,separators=(',',':'))
    tmp=Path(f'.data-{os.getpid()}.json')
    tmp.write_text(payload+'\n')
    tmp.replace('data.json')
    print('data.json',len(result),'models',len(payload)+1,'bytes',flush=True)


if __name__=='__main__':
    main()
