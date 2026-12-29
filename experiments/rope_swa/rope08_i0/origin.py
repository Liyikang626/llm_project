"""Layer-one residual decomposition, fixed-plane replacement, and phase control.
Outputs row means, no tokens or model weights. CPU torch. Run after moments.py.
"""
from pathlib import Path
import numpy as np, torch, csv, os
import intervene as iv
p=iv.p
D=Path(__file__).resolve().parent
I=[0,16]
def denomin(x,norm):
    return torch.sqrt(x.square().mean(-1,keepdim=True)+norm.eps)
def test():
    net,data,rows,meta=iv.inputs()
    train=[j for j,(s,r) in enumerate(p.schedule()[:32]) if r>=4]
    assert len(train)==20 and not set(train).intersection(j for j,_,_ in rows)
    # Centroids fixed on twenty rows strictly separate from the twelve probe rows.
    qu=ku=nn=0
    for j in train:
        with np.load(D/'moments'/f'{j:02d}.npz') as f:
            qu=qu+f['Q'][1,18:,:2,0];ku=ku+f['K'][1,3,:2,0]
            nn+=int(f['tokens'])
    qcent=torch.tensor(qu/nn);kcent=torch.tensor(ku/nn)
    a,b=net.layers[:2];attn=b.attn
    folder=D/'origin';folder.mkdir(exist_ok=True)
    for j,(order,source,row) in enumerate(rows):
        ids=torch.tensor(data[source][row,:iv.PREFIX],dtype=torch.long)
        edges=p.segments(ids.numpy())
        pos=torch.arange(len(ids))-torch.from_numpy(np.repeat(edges[:-1],np.diff(edges)))
        ctx=(edges,*net.rotary_emb(pos[:,None]))
        idx=torch.where((pos>=512)&(ids!=iv.EOD))[0]
        if len(idx)==0:continue
        E=net.embed(ids)
        A=a.attn.o_proj(iv.gated_heads(a,E,1,ctx).flatten(1))
        M=a.mlp(a.mlp_norm(E+A))
        X=E+A+M
        zl=b.attn_norm(X)
        components=[E,A,M]
        results=[dict(order=order,row=row,source=source,label=f'L02Q{h:02d}',tokens=len(ids),queries=len(idx)) for h in range(18,24)]
        planes=[]
        for label,layer,norm,heads in [('q',attn.q_proj,attn.q_norm,24),('k',attn.k_proj,attn.k_norm,4)]:
            raw=layer(zl).view(len(X),heads,128)
            val=norm(raw)
            parts=[]
            for name,c in zip(('embedding','attn1','mlp1'),components):
                part=layer(c/denomin(X,b.attn_norm)*b.attn_norm.weight).view_as(raw)
                part=(part/denomin(raw,norm)*norm.weight)[...,I]
                parts.append(part)
            torch.testing.assert_close(sum(parts),val[...,I],atol=2e-5,rtol=5.e-5)
            for name,c in zip(('embedding','attn1','mlp1','full'),parts+[val[...,I]]):
                xy=c.double().mean(0)
                for u,r in enumerate(results):
                    i=u+18 if label=='q' else 3
                    r[label+'_'+name+'_x'],r[label+'_'+name+'_y']=xy[i].tolist()
            planes.append(val)
        Q,K=planes
        d=torch.arange(513)
        keys=idx[:,None]-d
        def scores(q,k):
            qr=p.rotate(q,*ctx[1:])[idx,18:].transpose(0,1)
            kr=p.rotate(k,*ctx[1:])[:,3].T
            return (qr@kr).gather(2,keys.expand(6,-1,-1)).double()/128**.5
        S=scores(Q,K)
        orig=S.softmax(-1)
        value=attn.v_proj(zl).reshape(len(ids),4,128)[:,3]
        gate=attn.g_proj(zl).sigmoid().reshape(len(ids),24,128)[idx,18:]
        reference=iv.gated_heads(b,X,2,ctx)[idx,18:]
        got=(torch.zeros(6,len(idx),len(ids)).scatter_(2,keys.expand(6,-1,-1),orig.float())@value).transpose(0,1)*gate
        assert (got-reference).norm()/reference.norm()<5e-5
        def record(name,P):
            mean=P.mean(1); top=P.argmax(2)
            for h,r in enumerate(results):
                r[name+'_peak']=int(mean[h].argmax())
                for t in range(3):
                    r[name+'_p'+str(t)]=float(mean[h,t])
                    r[name+'_top'+str(t)]=float((top[h]==t).double().mean())
                r[name+'_tv']=float(.5*(P[h]-orig[h]).abs().sum(1).mean())
        record('actual',orig)
        # With q,k fixed change only the phase of K in plane 0 by ±1 radian.
        # +1 -> preferred relative distance +1. No other coordinates change.
        q0=Q[idx,18:][:,:,I].double().transpose(0,1)
        k0=K[:,3,I].double()[keys]
        aa=q0[:,:,0,None]*k0[:,:,0]+q0[:,:,1,None]*k0[:,:,1]
        bb=q0[:,:,0,None]*k0[:,:,1]-q0[:,:,1,None]*k0[:,:,0]
        def plane(x,a=aa,b=bb):
            return (a*x.double().cos()+b*x.double().sin())/128**.5
        remainder=S-plane(d)
        for label,shift in [('earlier_peak',-1),('later_peak',1)]:
            modified=remainder+plane(d-shift)
            k=K.clone()
            k[:,3,0]=K[:,3,0]*np.cos(shift)-K[:,3,16]*np.sin(shift)
            k[:,3,16]=K[:,3,0]*np.sin(shift)+K[:,3,16]*np.cos(shift)
            torch.testing.assert_close(modified,scores(Q,k),atol=3e-5,rtol=3e-5)
            record(label,modified.softmax(-1))
        const=plane(d,(qcent@kcent)[:,None,None],(qcent[:,0]*kcent[1]-qcent[:,1]*kcent[0])[:,None,None])
        record('constant',(remainder+const).softmax(-1))
        record('drop0',remainder.softmax(-1))
        # Recompute q,k and all denominators when skipping first-layer branches.
        for mode,y in [('embedding_only',E),('skip_mlp',E+A),('skip_attn',E+a.mlp(a.mlp_norm(E)))]:
            z=b.attn_norm(y)
            q=attn.q_norm(attn.q_proj(z).view_as(Q))
            k=attn.k_norm(attn.k_proj(z).view_as(K))
            record(mode,scores(q,k).softmax(-1))
        with (folder/f'row_{j:03d}.csv').open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
        print(j,source,row,len(idx),flush=True)
if __name__=='__main__':
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS','12')));torch.set_num_interop_threads(1)
    with torch.inference_mode():test()
