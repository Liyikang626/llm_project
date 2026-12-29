"""Verify peak-score aggregates and compute operator-norm bounds in each head."""
from measure import BASE,ROOT,checkpoint,p,JOBS
RUNS=[JOBS[0], JOBS[-2], JOBS[-1], ('swa16_alibi',3815)]
import numpy as np
import torch
import json

def limits(layer,num,dmax):
    # For one rotating plane, Dq R(-d) Dk has constant squared determinant.
    # Its squared Frobenius norm is a convex combination of aligned/swapped energies.
    q,k=[abs(w.weight.detach().numpy().astype(float)) for w in [layer.attn.q_norm,layer.attn.k_norm]]
    phi=np.arange(dmax+1)[:,None]*p.THETA[:num]
    a,b,c,d=q[:num],q[16:16+num],k[:num],k[16:16+num]
    frob=((a*c)**2+(b*d)**2)*np.cos(phi)**2+((a*d)**2+(b*c)**2)*np.sin(phi)**2
    det2=(a*b*c*d)**2
    eig=(frob+np.sqrt(np.maximum(frob*frob-4*det2,0)))/2
    # Repeated singular values are susceptible to cancellation in the quadratic form.
    matrix=np.empty((*phi.shape,2,2))
    matrix[:,:,0,0]=a*c*np.cos(phi);matrix[:,:,0,1]=a*d*np.sin(phi)
    matrix[:,:,1,0]=-b*c*np.sin(phi);matrix[:,:,1,1]=b*d*np.cos(phi)
    spectral=np.linalg.svd(matrix,compute_uv=False)[...,0]
    np.testing.assert_allclose(np.sqrt(eig),spectral,atol=4e-7,rtol=4e-7)
    best=max((q*k).max(),spectral.max())
    return float(np.sqrt(128)*best)

def main():
    metadata=[];values=[]
    p.torch=torch
    torch.set_num_threads(1)
    for tag,step in RUNS:
        folder=BASE/'maxima'/f'{tag}_{step:04d}'
        info=json.loads((folder/'info.json').read_text())
        data=np.stack([np.load(folder/f'{j:02d}.npy',allow_pickle=False) for j in range(32)])
        if tag=='swa16_alibi':
            mode=tag;path=ROOT/'runs'/tag/'184899'/'final.pt'
        else:
            mode='baseline' if tag=='baseline_final' else 'partial'
            path=checkpoint(tag,step)
        net,old=p.load_checkpoint(mode,path)
        assert info['sha']==old['sha256']
        info['op_norm_scaled']=[limits(layer,old['nfreq'][l],16383 if l==3 else 512) for l,layer in enumerate(net.layers)]
        del net
        assert np.all(abs(data[:,:,:,:2])<=np.array(info['op_norm_scaled'])[None,:,None,None]+1e-6)
        assert np.all(data[:,:,:,4].sum(0)==np.array([195817384]*3+[658159463]+[195817384]*2)[:,None])
        assert np.isfinite(data).all()
        print(tag,step,'upper bounds',np.round(info['op_norm_scaled'],5),'observed',data[...,0].max())
        metadata.append(info);values.append(data)
    np.savez_compressed(BASE/'peaks.npz',metadata=json.dumps(metadata),raw=np.array(values))

if __name__=='__main__':
    with torch.inference_mode():main()
