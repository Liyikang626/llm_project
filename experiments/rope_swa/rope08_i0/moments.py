"""Q and K directional statistics and true short/alias logit gaps."""
import torch,os,csv,hashlib,json,sys,time
import numpy as np
from pathlib import Path
import collect as c
P=Path(__file__).resolve().parent
LABELS={1:[0,1,18,19,20,21,22,23],2:list(range(24)),3:[1,18,19,20,21,22,23],4:[2,13],5:[12,18],6:[0,19],7:[9,11]}
DS=[1,0,2,7,8,13,428,512]
def vectors(t):
    v=t[:,:,:32].view(len(t),-1,2,16).double()
    mag=v.norm(dim=2)
    return torch.cat((v,v/mag.clamp_min(1.e-15).unsqueeze(2),mag.unsqueeze(2),
                  mag.square().unsqueeze(2)),dim=2).sum(0).numpy()
def forward(net,x,j):
    edges=c.segments(x);tt=np.arange(len(x));start=np.repeat(edges[:-1],np.diff(edges))
    ids=torch.from_numpy(tt[tt-start>=512])
    co,si=net.rotary_emb(torch.from_numpy((tt-start)[:,None]))
    h=net.embed(torch.tensor(x.astype(np.int64)))
    VQ=[];VK=[];T=[];tags=[];matches=[]
    for l,block in enumerate(net.layers,1):
        z=block.attn_norm(h);a=block.attn
        q=a.q_norm(a.q_proj(z).reshape(-1,24,128)).contiguous()
        k=a.k_norm(a.k_proj(z).reshape(-1,4,128)).contiguous()
        VQ.append(vectors(q));VK.append(vectors(k))
        qr=c.rotate(q,co,si);kr=c.rotate(k,co,si)
        for hh in LABELS[l]:
            tags.append(f'L{l:02d}Q{hh:02d}')
            u=qr[ids,hh].double()
            arr=[]
            for d in DS:
                w=kr[ids-d,hh//6].double()
                t=(u*w)/128**.5
                r=torch.cat((t[:,:16]+t[:,16:32],t[:,32:].sum(-1,keepdim=True)),dim=-1)
                if d in (0,1,2,428):
                    q0=q[ids,hh,0].double();q1=q[ids,hh,16].double()
                    k0=k[ids-d,hh//6,0].double();k1=k[ids-d,hh//6,16].double()
                    expected=((q0*k0+q1*k1)*np.cos(d)+(q0*k1-q1*k0)*np.sin(d))/128**.5
                    torch.testing.assert_close(expected,r[:,0],rtol=2e-5,atol=1e-5)
                # 16 rotated contributions, NoPE block, complete score.
                total=r.sum(-1,keepdim=True)
                arr.append(torch.cat([r,total],dim=1))
            S=torch.stack(arr,0)
            T.append(S.sum(1).numpy())
            diff=S[0,None]-S
            matches.append(torch.stack([(diff[:,:,17]>0).sum(1),(diff[:,:,0]>0).sum(1),
                         ((diff[:,:,17]-diff[:,:,0])>0).sum(1),
                         ((diff[:,:,17]-diff[:,:,7])>0).sum(1)],1).numpy())
        if l==7:break
        z=c.attention(qr,kr,a.v_proj(z).reshape(-1,4,128),edges,l%4==0)
        h=h+a.o_proj(z*torch.sigmoid(a.g_proj(block.attn_norm(h))))
        h=h+block.mlp(block.mlp_norm(h))
    return dict(count=len(ids),tokens=len(x),Q=VQ,K=VK,labels=tags,sums=T,wins=matches,dist=DS)
def main():
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS','12')));torch.set_num_interop_threads(1)
    meta=json.loads((P/'data/metadata.json').read_text());data,manifest=c.dataset(c.VAL)
    with c.CHECKPOINT.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==meta['sha256']
    assert meta['validation_sha256']=={k:manifest[k]['sha256'] for k in data}
    net=c.load(c.CHECKPOINT)
    (P/'moments').mkdir(exist_ok=True)
    for j in range(int(sys.argv[1]),32,int(sys.argv[2])):
        src,row=c.schedule()[j];st=time.monotonic()
        res=forward(net,data[src][row],j)
        np.savez_compressed(P/'moments'/f'{j:02d}.npz',**res,source=src,row=row)
        print(j,src,row,res['count'],round(time.monotonic()-st,1),flush=True)
if __name__=='__main__':
    with torch.inference_mode():main()
