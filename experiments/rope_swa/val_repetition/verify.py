"""Independent exact-run check and brief diagnostics for the three shortest periods."""
from pathlib import Path
import json,numpy as np,hashlib
from tokenizers import Tokenizer
p=Path('/cfs/datasets/course-llm-pretrain/val')
meta=json.loads(Path('data/metadata.json').read_text())['validation_sha256']
tok=Tokenizer.from_file('/cfs/tokenizers/course-qwen-tokenizer/tokenizer.json')
results=[];sample=[]
for s,sha in meta.items():
    f=p/(s+'.bin')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==sha
    data=np.memmap(f,mode='r',dtype='<u2').reshape(-1,16385)
    for j,x in enumerate(data[:,:16384]):
        q,intervals=json.loads(Path(f'out/{s}_{j:03d}.json').read_text())
        edges=np.r_[0,np.flatnonzero(x[:-1]==32770)+1,len(x)]
        mask=np.zeros(len(x),bool);rep=mask.copy();strict=[]
        for a,b in zip(edges,edges[1:]):
            seq=x[a:b]
            if len(seq)<1024:continue
            for d in range(1,len(seq)//3+1):
                hits=(seq[d:]==seq[:-d])
                if np.count_nonzero(hits)<max(1024-d,2*d):continue
                # Consecutive runs of matching pairs are counted directly, without a window mean.
                changes=np.flatnonzero(np.diff(np.r_[False,hits,False])).reshape(-1,2)
                for u,v in changes[changes[:,1]-changes[:,0]>=max(1024-d,2*d)]:
                    start,stop=int(a+u),int(a+v+d)
                    mask[start:stop]=True;rep[start+d:stop]=True
                    assert np.array_equal(x[start:stop],np.resize(x[start:start+d],stop-start))
                    strict.append((start,stop,d))
        assert mask.sum()==q['span_1024_100'] and rep.sum()==q['copy_1024_100']
        # Independent rolling-window check for all reported 90% candidate lags, including matched copies.
        near=np.zeros(len(x),bool);copies=near.copy()
        for a,b,d in set((r['doc_start'],r['doc_stop'],r['lag']) for r in intervals if r['cut']==90):
            n=max(1024,3*d)
            eq=(x[a+d:b]==x[a:b-d])
            sums=np.r_[0,eq.cumsum()]
            success=np.flatnonzero((sums[n-d:]-sums[:len(eq)+1-n+d])*10>=9*(n-d))
            # Mark every successful start, then use the most recent one to determine coverage.
            last=np.full(b-a,-100000,dtype=int);last[success]=success;last=np.maximum.accumulate(last)
            near[a:b]|=(np.arange(b-a)-last<n)
            copies[a+d:b]|=eq&(np.arange(d,b-a)-last[:-d]<n)
        assert near.sum()==q['span_1024_90'] and copies.sum()==q['copy_1024_90']
        stats=dict(source=s,row=j,exact=int(mask.sum()),exact_copies=int(rep.sum()),near=int(near.sum()),near_copies=int(copies.sum()))
        if strict:
            start,stop,d=min(strict,key=lambda r:(r[0]-r[1],r[2]))
            stats.update(start=start,stop=stop,lag=d)
            if d<=21:
                sample.append(dict(source=s,row=j,period=d,cycle=tok.decode(x[start:start+d].tolist(),skip_special_tokens=False)))
        results.append(stats)
print(json.dumps(dict(data=results,short_periods=sample),ensure_ascii=True))
