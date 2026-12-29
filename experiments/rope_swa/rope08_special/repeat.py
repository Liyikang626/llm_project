"""Content controls on full local windows. Summary tables only, no token sequences exported."""
from pathlib import Path
import csv,json,os,hashlib,sys,time
import numpy as np
import torch
from tokenizers import Tokenizer
import collect as c
from samples import EOD
P=Path(__file__).resolve().parent
CHOSEN={2:[20,21,22,23],5:[12,18,19,20,21,22,23],6:[0,1,2,3]}
def kind(t):
    s=t.strip()
    if not s:return 'space'
    if '\ufffd' in s:return 'byte'
    if s.isdigit():return 'digit'
    if any(u.isalpha() for u in s):return 'letter'
    return 'symbol'
def forward(net,x,j,categories):
    edges=c.segments(x);tt=np.arange(len(x));start=np.repeat(edges[:-1],np.diff(edges))
    ids=(np.arange(0,len(x),16)+np.random.default_rng(18471+j).integers(0,16,len(x)//16))
    ids=ids[ids-start[ids]>=512]
    key=ids[:,None]-np.arange(513)
    lab=x[ids,None];cat=categories[lab[:,0]]
    eligible=((ids+1<len(x))&(lab[:,0]!=EOD))
    nxt=x[np.minimum(ids+1,len(x)-1),None]
    masks={
        'same':(key<ids[:,None])&(x[key]==lab),
        'after':(key<ids[:,None])&(key>start[ids,None])&(x[key-1]==lab),
        'next':(key<ids[:,None])&(x[key]==nxt)&eligible[:,None],
    }
    masks['both']=masks['after']&masks['next']
    groups={'all':np.ones(len(ids),bool),**{k:cat==k for k in ['letter','digit','space','symbol','byte']}}
    groups['not_top100']=~np.isin(lab[:,0],np.argsort(np.bincount(x))[-100:])
    out=[]
    cc,ss=net.rotary_emb(torch.from_numpy((tt-start)[:,None]))
    h=net.embed(torch.tensor(x.astype(np.int64)))
    for l,block in enumerate(net.layers,1):
        z=block.attn_norm(h);att=block.attn
        q=att.q_norm(att.q_proj(z).reshape(-1,24,128))
        k=att.k_norm(att.k_proj(z).reshape(-1,4,128))
        qr=c.rotate(q,cc,ss);kr=c.rotate(k,cc,ss)
        for head in CHOSEN.get(l,()):
            # Use actual per-position rotated Q/K and compute only the chosen query stripes.
            u=qr[ids,head].unsqueeze(1); a=kr[key,head//6]
            parts=[]
            for sub in [slice(32,None),slice(0,32)]:
                parts.append((u[:,:,sub]*a[:,:,sub]).sum(-1)/128**.5)
            N,R=parts
            p=R+N
            scores={'actual':p,'no_N':R,'no_R':N}
            if (l,head) in [(5,18),(2,21),(6,0)]:
                for v in {7,4 if l==5 else 0}:
                    cols=[v,v+16]
                    base=(q[ids,head][:,None,cols]*k[key,head//6][:,:,cols]).sum(-1)
                    rotated=(u[:,:,cols]*a[:,:,cols]).sum(-1)
                    scores['unrotate'+str(v)]=p+(base-rotated)/128**.5
            for mode,sc in scores.items():
                prob=sc.double().softmax(-1).numpy()
                for group,b in groups.items():
                    if not b.any():continue
                    y=prob[b];pm=y.mean(0)
                    row=dict(label=f'L{l:02d}Q{head:02d}',mode=mode,kind=group,count=int(b.sum()),prev=pm[1],band=pm[8:17].sum())
                    for label,mask in masks.items():
                        flag=mask[b]
                        row[label]=(y*flag).sum()/len(y)
                        row[label+'_matched']=pm@flag.mean(0)
                        row[label+'_has']=flag.any(1).mean()
                        row[label+'_top']=flag[np.arange(len(y)),y.argmax(1)].mean()
                    out.append(row)
            del a
        if l==6:break
        mix=c.attention(qr,kr,att.v_proj(z).reshape(-1,4,128),edges,l%4==0)
        h=h+att.o_proj(mix*torch.sigmoid(att.g_proj(z)))
        h=h+block.mlp(block.mlp_norm(h))
    return out

def main():
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS','12')));torch.set_num_interop_threads(1)
    info=json.loads((P/'data/metadata.json').read_text())
    data,meta=c.dataset(c.VAL)
    assert {s:meta[s]['sha256'] for s in data}==info['validation_sha256']
    with c.CHECKPOINT.open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==info['sha256']
    net=c.load(c.CHECKPOINT)
    tok=Tokenizer.from_file(str(c.TOKENIZER))
    cats=np.array([kind(tok.decode([i],skip_special_tokens=False)) for i in range(32801)])
    (P/'repeat').mkdir(exist_ok=True)
    for j in range(int(sys.argv[1]),32,int(sys.argv[2])):
        src,index=c.schedule()[j];t=time.monotonic()
        rows=forward(net,data[src][index],j,cats)
        with (P/'repeat'/f'{j:02d}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,['source','row',*rows[0]])
            w.writeheader();w.writerows(dict(source=src,row=index,**r) for r in rows)
        print(j,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    with torch.inference_mode():main()
