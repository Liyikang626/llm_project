from measure import BASE,ROOT,p,checkpoint
import sys,ctypes,os,json
import numpy as np
import torch

RUNS=[('trajectory',0),('trajectory',3815),('baseline_final',3815),('swa16_alibi',3815)]
def main(task):
    tag,step=RUNS[task]
    p.torch=torch
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    torch.set_num_interop_threads(1)
    if tag=='swa16_alibi':
        path=ROOT/'runs'/'swa16_alibi'/'184899'/'final.pt'
        mode=tag
    else:
        path=checkpoint(tag,step)
        mode='partial' if tag=='trajectory' else 'baseline'
    net,info=p.load_checkpoint(mode,path)
    nf=np.asarray(info['nfreq']);slopes=np.asarray(info['slopes'])
    xs,meta=p.dataset(p.Path('/cfs/datasets/course-llm-pretrain/val'))
    checks=json.loads((ROOT/'metrics/baseline.json').read_text())
    assert {k:meta[k]['sha256'] for k in xs}==checks['validation_sha256']
    # An upper bound for max_d ||diag(gq) R(d) diag(gk)||_2 is given
    # by independent maxima on each rotation plane. No mixing across planes.
    bounds=[]
    for i,layer in enumerate(net.layers):
        g,h=[abs(w.weight.detach().numpy().astype(float)) for w in [layer.attn.q_norm,layer.attn.k_norm]]
        fx=(g*h).max()
        for j in range(nf[i]):
            fx=max(fx,max(g[j],g[j+16])*max(h[j],h[j+16]))
        bounds.append([g.max(),h.max(),np.sqrt(128)*(g*h).max(),np.sqrt(128)*fx])
    print(tag,step,info['sha256'],'gains and bounds',np.round(bounds,5).tolist(),flush=True)
    calc=ctypes.CDLL(str(BASE/'peak.so')).peaks
    calc.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*5
    calc.restype=None
    table={}
    def peak(q,k,lo,num):
        t=len(q)
        assert q.shape==(t,12,128) and k.shape==(t,4,128) and lo.shape==(t,)
        assert q.dtype==k.dtype==np.float32 and lo.dtype==np.int64
        assert all(x.flags.c_contiguous for x in [q,k,lo])
        if num not in table:
            a=np.arange(t)[:,None]*p.THETA[None,:]
            a[:,num:]=0
            table[num]=np.concatenate([np.cos(a),np.sin(a)],axis=1)
        out=np.zeros((12,7))
        calc(t,*(x.ctypes.data for x in [q,k,lo,table[num],out]))
        return out
    p.rolling=peak
    sub=BASE/'maxima'/f'{tag}_{step:04d}'
    sub.mkdir(exist_ok=True)
    (sub/'info.json').write_text(json.dumps(dict(sha=info['sha256'],run=tag,step=step,bounds=bounds)))
    for j,(src,row) in enumerate(p.schedule()[:32]):
        z=p.row_pass(net,xs[src][row],[dict(m=0,n=0)],nf,slopes)
        u=z['sums']
        assert np.all(u[...,4]==z['count'][:,0:1])
        assert np.all(abs(u[:,:,:2])<=np.array(bounds)[:,None,3:4]+1e-5)
        np.save(sub/f'{j:02d}.npy',u)
        print(j,src,'max',u[...,0].max(),flush=True)

if __name__=='__main__':
    with torch.inference_mode():main(int(sys.argv[1]))
