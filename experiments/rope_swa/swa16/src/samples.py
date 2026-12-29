"""Fixed validation rows and token occurrences. Indices are zero-based."""
import random
import hashlib
import numpy as np
import json

SOURCES=('climbmix','megamath-web-pro','swallowcode-v2')
ROWS=(128,64,64)
L=16384
EOD=32770

def dataset(root):
    out={}
    meta=json.loads((root/'manifest.json').read_text())['components']
    for s,r in zip(SOURCES,ROWS):
        f=root/(s+'.bin')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==meta[s]['sha256']
        out[s]=np.memmap(f,mode='r',dtype='<u2').reshape(r,L+1)[:,:L]
    return out,meta

def schedule():
    rng=random.Random(20261227)
    order=[]
    for r in ROWS:
        tail=list(range(4,r))
        rng.shuffle(tail)
        order.append([0,1,2,3]+tail)
    return [(SOURCES[s],order[s][i]) for j in range(64)
            for s,i in [(0,2*j),(1,j),(0,2*j+1),(2,j)]]

def segments(x):
    return np.array([0]+[int(i)+1 for i in np.flatnonzero(x[:-1]==EOD)]+[len(x)],dtype=np.int64)

def samples(xs,tokenizer):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(tokenizer))
    pairs=[]
    def add(s,r,m,n,cat):
        name=SOURCES[s]
        x=xs[name][r]
        b=segments(x)
        j=int(b.searchsorted(m,side='right')-1)
        lo,hi=map(int,b[j:j+2])
        m,n=int(m),int(n)
        assert lo<=n<=m<hi and m-n<=512 and x[m]!=EOD and x[n]!=EOD
        def decode(l,h):
            return tok.decode(x[max(lo,l):min(hi,h)].tolist(),skip_special_tokens=False)
        def context(t):
            return decode(t-7,t)+'【'+decode(t,t+1)+'】'+decode(t+1,t+8)
        pairs.append(dict(pair_id=f'P{len(pairs)+1:03d}',category=cat,source=name,row=r,m=m,n=n,distance=m-n,
                         q_text=decode(m,m+1),k_text=decode(n,n+1),q_id=int(x[m]),k_id=int(x[n]),
                         q_context=context(m),k_context=context(n),segment=j,segment_start=lo,segment_end_exclusive=hi,
                         m_in_segment=m-lo,n_in_segment=n-lo))
    # Query, key, relation code. Each of the first four rows has six hand-selected pairs.
    tags={'r':'语义或搭配','w':'弱关联对照','p':'标点或换行','s':'子词拼接','t':'同 token 复现',
          'f':'数学或代码结构','d':'自身位置'}
    manual=[
      [[(95,94,'r'),(95,8,'w'),(32,30,'r'),(67,64,'t'),(49,45,'p'),(16,15,'p')],
       [(13,12,'r'),(60,28,'t'),(60,12,'w'),(77,76,'r'),(47,46,'p'),(73,72,'s')],
       [(60,25,'r'),(60,42,'w'),(65,31,'t'),(61,36,'p'),(58,57,'s'),(25,25,'d')],
       [(47,34,'r'),(47,24,'w'),(47,45,'r'),(72,67,'p'),(70,34,'r'),(14,13,'r')]],
      [[(39,36,'r'),(39,5,'w'),(62,61,'f'),(67,63,'t'),(30,29,'s'),(54,31,'p')],
       [(39,38,'r'),(39,17,'w'),(46,45,'r'),(61,60,'r'),(84,79,'p'),(56,38,'t')],
       [(23,22,'r'),(45,44,'r'),(45,27,'w'),(41,23,'t'),(48,47,'f'),(56,56,'d')],
       [(14,3,'r'),(71,14,'w'),(17,6,'t'),(11,7,'p'),(88,87,'f'),(95,81,'t')]],
      [[(62,61,'r'),(62,7,'w'),(68,67,'r'),(51,25,'t'),(11,8,'p'),(96,74,'t')],
       [(50,48,'p'),(58,56,'p'),(62,61,'f'),(68,15,'t'),(91,89,'p'),(99,95,'f')],
       [(78,77,'f'),(78,25,'w'),(39,38,'r'),(86,84,'f'),(93,87,'f'),(100,99,'s')],
       [(25,6,'t'),(23,22,'r'),(54,52,'p'),(51,13,'w'),(82,75,'f'),(70,70,'d')]]
    ]
    for s,rows in enumerate(manual):
        for r,triples in enumerate(rows):
            for m,n,t in triples:
                add(s,r,m,n,tags[t])
    # Reproducible exact-distance controls. Never cross EOD or a row boundary.
    rng=random.Random(51423)
    for s in range(3):
        for j,d in enumerate([0,1,2,4,8,16,32,64,128,256,511,512]):
            r=j%4
            x=xs[SOURCES[s]][r]
            b=segments(x)
            t=np.arange(len(x))
            valid=(t-np.repeat(b[:-1],np.diff(b))>=d)&(x!=EOD)
            for m in rng.sample(list(np.flatnonzero(valid)),100):
                if all((tok.decode([int(x[a])],skip_special_tokens=False).strip() and
                        '�' not in tok.decode([int(x[a])],skip_special_tokens=False)) for a in [m,m-d]):
                    if not any((p['source'],p['row'],p['m'],p['n'])==(SOURCES[s],r,m,m-d) for p in pairs):
                        add(s,r,m,m-d,'距离对照')
                        break
            else:
                raise ValueError('missing distance control')
    assert len({(p['source'],p['row'],p['m'],p['n']) for p in pairs})==len(pairs)==108
    return pairs
