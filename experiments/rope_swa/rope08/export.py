"""Aggregate the 32 CPU shards' row records into scalar measurements (no raw Q or K)."""
import csv,json,math,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from samples import L,schedule,SOURCES
RAW=ROOT/'raw'
OUT=ROOT/'data'
MODEL='partial08'
THETA=np.array([100000.**(-i/16) for i in range(16)])
SCALE=1/math.sqrt(128)
LAYERS,HEADS=20,24

def write(file,cols,entries):
    with (OUT/file).open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(cols.split())
        w.writerows(entries)

def phase(a,b):
    c=np.hypot(a,b)
    phi=np.arctan2(b,a)
    offset=np.where(c==0,np.nan,np.where(phi>0,phi,phi+2*np.pi)/THETA)
    assert np.all((c==0)|((offset>0)&(offset<=2*np.pi/THETA)))
    return c,offset

def fixed_pair(id_order,probes,Q,K):
    assert len(probes)==len(set(id_order))==len(id_order)==108
    idx=[id_order.index(p['pair_id']) for p in probes]
    q=np.concatenate(Q,axis=0)[idx].astype(np.float64)
    k=np.concatenate(K,axis=0)[idx].astype(np.float64)[:,:,np.arange(24)//6,:]
    assert q.shape==k.shape==(108,20,24,128)
    m=np.array([p['m_in_segment'] for p in probes])
    n=np.array([p['n_in_segment'] for p in probes])
    distance=m-n
    assert np.array_equal(distance,[p['distance'] for p in probes])
    assert np.all((distance>=0)&(distance<=512))
    qx,qy=q[...,:16],q[...,16:32]
    kx,ky=k[...,:16],k[...,16:32]
    A=qx*kx+qy*ky
    B=qx*ky-qy*kx
    C,a=phase(A,B)
    np.testing.assert_allclose(C,np.hypot(qx,qy)*np.hypot(kx,ky),atol=1e-11,rtol=1e-12)
    qk=q*k
    qk[...,:32]=np.nan
    nope=qk[...,32:].sum(-1)
    rope_dot=(C*np.cos(THETA*(distance[:,None,None,None]-np.nan_to_num(a)))).sum(-1)
    dot=rope_dot+nope
    logit=dot*SCALE
    def rotated(u,v,pos):
        phi=pos[:,None,None,None]*THETA
        return u*np.cos(phi)-v*np.sin(phi),v*np.cos(phi)+u*np.sin(phi)
    q1,q2=rotated(qx,qy,m)
    k1,k2=rotated(kx,ky,n)
    ref=(q1*k1+q2*k2).sum(-1)+np.einsum('...j,...j->...',q[...,32:],k[...,32:])
    np.testing.assert_allclose(dot,ref,atol=1e-8,rtol=1e-10)
    np.savez_compressed(OUT/'fixed.npz',pair_id=np.array([p['pair_id'] for p in probes]),theta=THETA,
                        distance=distance,C=C,a=a,qk=qk,nope_sum=nope,rope_dot=rope_dot,logit=logit)
    return dict(max_abs_dot_error=float(np.max(abs(ref-dot))),max_abs_logit_error=float(np.max(abs(ref*SCALE-logit))))

def summarize(sums,count):
    vals=sums/count[:,None,0,None]
    A,B,mean_C=vals[...,:16],vals[...,16:32],vals[...,32:48]
    C,a=phase(A,B)
    rho=np.divide(C,mean_C,out=np.full_like(C,np.nan),where=mean_C!=0)
    signed,absolute=vals[...,48:176],vals[...,176:304]
    assert np.all(abs(signed)<=absolute+1e-9) and np.nanmax(rho)<=1+1e-10
    np.testing.assert_allclose(signed[...,:16]+signed[...,16:32],A,atol=1e-9,rtol=1e-10)
    def val(v):
        return v if math.isfinite(v) else 'NA'
    R,J,H=[],[],[]
    for l,h in np.ndindex(20,24):
        head=[MODEL,l+1,h,h//6]
        num=int(count[l,0])
        for i in range(16):
            z=l,h,i
            R.append([i,THETA[i],C[z],val(a[z]),*head,A[z],B[z],mean_C[z],val(rho[z]),num])
        for j in range(32,128):
            J.append([j,signed[l,h,j],absolute[l,h,j],*head,'nope',num])
        H.append([*head,num,count[l,1]/num,signed[l,h,32:].sum(),0.,0.,0.,0.,0.])
    return R,J,H

def main():
    OUT.mkdir(exist_ok=True)
    info=json.loads((RAW/'model.json').read_text())
    probes=json.loads((RAW/'pairs.json').read_text())
    assert info['model']==MODEL and info['frequencies']==THETA.tolist()
    sums=np.zeros((3,20,24,304))
    counts=np.zeros((3,20,2),dtype=np.int64)
    Q,K,ids,rows=[],[],[],[]
    for j,(src,row) in enumerate(schedule()[:32]):
        with np.load(RAW/f'row_{j:03d}.npz',allow_pickle=False) as r:
            assert str(r['tag'])==info['tag'] and str(r['source'])==src and int(r['row'])==row
            assert r['ids'].tolist()==[p['pair_id'] for p in probes if p['source']==src and p['row']==row]
            edge=r['edges']
            assert edge[0]==0 and edge[-1]==L
            dist=np.arange(L)-np.repeat(edge[:-1],np.diff(edge))
            count=r['count']
            for layer in range(20):
                d=dist if (layer+1)%4==0 else np.minimum(dist,512)
                assert count[layer,0]==(d+1).sum() and count[layer,1]==(d*(d+1)//2).sum()
            sums[SOURCES.index(src)]+=r['sums']
            counts[SOURCES.index(src)]+=count
            Q.append(r['q']); K.append(r['k']); ids.extend(r['ids'].tolist())
            rows.append([j,src,row,len(edge)-1,count[0,0],count[3,0],L])
    total=counts.sum(0)
    assert total[:,0].tolist()==[658159463 if l%4==3 else 195817384 for l in range(20)]
    R,J,H=summarize(sums.sum(0),total)
    per_source=[]
    for ss,src in enumerate(SOURCES):
        srows,_,_=summarize(sums[ss],counts[ss])
        per_source.extend([[src,*x] for x in srows])
    columns='i theta C a model layer head kv_head A B mean_C rho n_pairs'
    write('rope.csv',columns,R)
    write('by_source.csv','source '+columns,per_source)
    write('dims.csv','j mean_qk mean_abs_qk model layer head kv_head group n_pairs',J)
    write('heads.csv','model layer head kv_head n_pairs mean_distance nope_sum alibi_qk_sum slope mean_bias bias_512 alibi_logit',H)
    write('validation_rows.csv','order source row n_segments local_pairs global_pairs input_tokens',rows)
    cols='pair_id category source row m n distance q_text k_text q_id k_id m_in_segment n_in_segment'
    write('pairs.csv',cols,([p[k] for k in cols.split()] for p in probes))
    err=fixed_pair(ids,probes,Q,K)
    info.pop('tag')
    info.update(err,rows=32,tokens=32*L,segments=sum(r[3] for r in rows),fixed_pairs=len(probes),
                visible_pairs_per_head=total[:,0].tolist(),mean_distance=(total[:,1]/total[:,0]).tolist(),
                frequencies_measured=len(R),unrotated_entries=len(J),nfreq=[16]*20)
    (OUT/'metadata.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print('done',len(R),len(J),len(H),err,flush=True)
    for layer in range(20):
        c=np.array([r[2] for r in R if r[5]==layer+1]).reshape(24,16)
        print('layer',layer+1, 'n7', (c.argmax(1)==7).sum(), 'peak',c.mean(0).argmax(),'C7',c[:,7].mean())
if __name__=='__main__':
    main()
