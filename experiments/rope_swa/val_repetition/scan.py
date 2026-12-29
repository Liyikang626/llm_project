"""Detect within-document periodic stretches in every input of fixed 16K validation."""
from pathlib import Path
import csv,sys,hashlib,json,time
import numpy as np
ROOT=Path(__file__).resolve().parent
VAL=Path('/cfs/datasets/course-llm-pretrain/val')
L=16384;EOD=32770
CONFIGS=[(1024,90),(1024,100),(1024,95),(1024,80),(512,90),(2048,90),(4096,90)]
def spans(idx,width):
    if not len(idx):return
    splits=np.flatnonzero(np.diff(idx)>width)+1
    for group in np.split(idx,splits):
        yield int(group[0]),int(group[-1]+width)
def count_runs(x,minw=512):
    """Per document. [a,b) is a union of windows at the given period."""
    n=len(x)
    for d in range(1,n//3+1):
        same=x[d:]==x[:-d];total=int(np.count_nonzero(same))
        if total*10<8*(max(minw,3*d)-d):continue
        prefix=np.empty(len(same)+1,dtype='i');prefix[0]=0
        np.cumsum(same,dtype='i',out=prefix[1:])
        cache={}
        for base,pct in CONFIGS:
            w=max(base,3*d)
            if w>n:continue
            t=w-d
            if total*100<pct*t:continue
            if t not in cache:cache[t]=prefix[t:]-prefix[:-t]
            scores=cache[t]
            idx=np.flatnonzero(scores*100>=pct*t)
            for a,b in spans(idx,w):
                matches=int(prefix[b-d]-prefix[a])
                yield base,pct,d,a,b,matches,int(scores[a:b-w+1].max()),t
def one(x,source,row):
    edges=np.r_[0,np.flatnonzero(x[:-1]==EOD)+1,len(x)]
    pos=np.arange(len(x))-np.repeat(edges[:-1],np.diff(edges))
    ids=np.flatnonzero(pos>=512)
    if len(ids):
        counts=np.zeros(512,dtype=np.int64)
        for j in range(0,len(ids),1024):
            m=ids[j:j+1024,None]
            counts+=(x[m]==x[m-np.arange(1,513)]).sum(axis=0)
        lag=int(counts.argmax()+1);nr=int(counts.max())
    else:lag=nr=0
    z=dict(source=source,row=row,segments=len(edges)-1,eod=int((x==EOD).sum()),full_n=len(ids),full_d=lag,full_same=nr,full_ratio=nr/len(ids) if len(ids) else None)
    runs=[]
    mask={c:np.zeros(len(x),bool) for c in CONFIGS}
    copied={c:np.zeros(len(x),bool) for c in CONFIGS}
    # A row may contain many documents. No comparison crosses EOD.
    for ia,ib in zip(edges[:-1],edges[1:]):
        y=x[ia:ib]
        if len(y)<512:continue
        for base,pct,d,a,b,num,peak,den in count_runs(y):
            seq=y[a:b];r=base,pct
            mask[r][ia+a:ia+b]=True
            copied[r][ia+a+d:ia+b]|=seq[d:]==seq[:-d]
            if r in ((1024,90),(1024,100)):
                runs.append(dict(source=source,row=row,doc_start=int(ia),doc_stop=int(ib),min_width=base,cut=pct,lag=d,start=int(ia+a),stop=int(ia+b),length=b-a,matches=num,pairs=b-a-d,ratio=num/(b-a-d),best=peak/den,unique=int(len(np.unique(seq)))))
    for r,m in mask.items():
        key='%s_%s'%r
        z['span_'+key]=int(m.sum());z['copy_'+key]=int(copied[r].sum())
        assert not np.any(copied[r]&~m)
    z['full_in_covered']=int(mask[1024,90][ids].sum())
    z['full_in_copy']=int(copied[1024,90][ids].sum())
    z['eod_in_covered']=int((mask[1024,90]&(x==EOD)).sum())
    return z,runs
def check():
    rng=np.random.default_rng(42);u=rng.integers(0,1000,374,dtype=np.uint16)
    x=np.tile(u,5)
    z,r=one(x,'test',1);assert z['span_1024_100']==len(x) and z['copy_1024_100']==len(x)-374 and z['full_d']==374
    x[931]=2500
    z,r=one(x,'test',2);assert z['span_1024_100']==0 and z['span_1024_90']==len(x)
    y=np.tile(np.r_[u[:349],EOD],4)
    z,r=one(y,'test',3);assert z['span_1024_90']==0 and z['full_n']==0
    print('tests passed',flush=True)
def main():
    check()
    dig=json.load(open(ROOT/'data/metadata.json'))['validation_sha256']
    manifest=json.load(open(VAL/'manifest.json'))
    out=ROOT/'out';out.mkdir(exist_ok=True)
    for s,desc in manifest['components'].items():
        f=VAL/(s+'.bin')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==desc['sha256']==dig[s]
        data=np.memmap(f,mode='r',dtype='<u2').reshape(desc['rows'],L+1)
        after=time.monotonic()
        for j in range(int(sys.argv[1]),len(data),int(sys.argv[2])):
            z,r=one(data[j,:L],s,j)
            (out/f'{s}_{j:03d}.json').write_text(json.dumps([z,r]))
        print(s,round(time.monotonic()-after,2),flush=True)
if __name__=='__main__':main()
