"""Transfer bit masks, optional gold flags and remaining teacher words. Self-contained rANS."""
import numpy as np
from pathlib import Path
import math,struct,zlib,hashlib
from collections import defaultdict
V=151936
EOS=(151643,151645)
KEYS=(551097,600106,649115)
ARMS=('self','mix','count','where','hit','word')
H=struct.Struct('<4sIII'); L=1<<38; M=1<<25
def encode(events):
    x=L;body=bytearray()
    for lo,f,n in reversed(events):
        lo,f,n=int(lo),int(f),int(n)
        assert f>0 and lo>=0 and lo+f<=1<<n
        while x>=((L>>n)<<8)*f:body.append(x&255);x>>=8
        x=((x//f)<<n)+x%f+lo
    return struct.pack('<Q',x)+body[::-1]
class Reader:
    def __init__(self,p):
        self.data=p;self.i=8;self.x=struct.unpack_from('<Q',p)[0]
    def val(self,n):return self.x%(1<<n)
    def read(self,lo,f,n):
        lo,f,n=int(lo),int(f),int(n)
        k=self.val(n)
        assert lo<=k<lo+f
        self.x=(self.x>>n)*f+k-lo
        while self.x<L:
            self.x=(self.x<<8)+self.data[self.i];self.i+=1
    def finish(self):assert self.x==L and self.i==len(self.data)
def bit(counts,ctx,stream,v=None):
    hist=counts[ctx]
    b=(hist[0]*65534)//sum(hist)+1
    if v is None:v=stream.val(16)>=b
    event=(b,65536-b,16) if v else (0,b,16)
    if type(stream)==list:stream.append(event)
    else:stream.read(*event)
    hist[int(v)]+=2
    return bool(v)
def cdf(row,forbidden,alt):
    # Exact integer tick allocation. Masked symbols get zero probability.
    assert row.shape==(V,) and np.isfinite(row).all()
    q=row.astype(np.float64)
    blocked=np.asarray(sorted(set(map(int,forbidden))),dtype='i')
    q[blocked]=-np.inf
    p=np.exp(q-np.max(q));p*=.5/p.sum()
    p[alt]+=.5
    ticks=(p*(M-V+len(blocked))).astype(np.int64)+1
    ticks[blocked]=0
    ticks[alt]+=M-int(ticks.sum())
    assert ticks[alt]>0 and (ticks<0).sum()==0
    return np.cumsum(ticks)
def code_row(table,key,arm,*,teacher=None,payload=None):
    """Encode when teacher is supplied, otherwise decode a packet (or use shared input)."""
    g,s,c,c2,eligible,d0,ps,pg,z=(table[k] for k in ['gold','s','c','c2','eligible','d0','ps','pg','z'])
    n=len(g);sending=teacher is not None
    assert arm in ARMS and key in KEYS
    assert n==[1046,1059,1041][KEYS.index(key)] or table.get('test',False)
    assert np.array_equal(eligible,~np.isin(s,EOS)) and np.all(~d0|eligible)
    assert np.all(c!=s) and np.all(c2!=s) and not np.isin(c,EOS).any() and not np.isin(c2,EOS).any()
    assert (c2!=g).all() and np.array_equal(c2[c!=g],c[c!=g])
    marker=b'BC1'+bytes([ARMS.index(arm)])
    info={}
    def finish(y,body):
        if arm in ('self','mix'):blob=b''
        else:blob=H.pack(marker,key,n,zlib.crc32(body))+body
        return y,blob,info
    if arm in ('self','mix'):
        assert payload in (None,b'')
        return finish(s.copy() if arm=='self' else np.where(d0,c,s),b'')
    if sending:
        assert payload is None and teacher.shape==s.shape
        d=eligible & (teacher!=s) & ~np.isin(teacher,EOS)
        num=int(d.sum())
    else:
        mark,seed,count,crc=H.unpack_from(payload)
        raw=payload[H.size:]
        assert (mark,seed,count,crc)==(marker,key,n,zlib.crc32(raw))
    if arm=='count':
        if not sending:num=struct.unpack('<H',raw)[0]
        allow=np.flatnonzero(eligible)
        assert 0<=num<=len(allow)
        idx=allow[np.lexsort((allow,ps[allow],~d0[allow]))][:num]
        y=s.copy();y[idx]=c[idx]
        assert int((y!=s).sum())==num
        return finish(y,struct.pack('<H',num))
    stream=[] if sending else Reader(raw)
    if not sending:d=np.zeros(n,dtype=bool)
    counts=defaultdict(lambda:[1,1])
    for j in np.flatnonzero(eligible):
        ctx=(bool(d0[j]),bool(s[j]==g[j]),int(ps[j]>=.1)+int(ps[j]>=.75))
        d[j]=bit(counts,ctx,stream,d[j] if sending else None)
    def cost(part):
        if not sending:return
        bits=sum(n-math.log2(f) for _,f,n in stream)
        info[part]=bits-sum(info.values())
    cost('where_bits')
    y=np.where(d,c,s)
    if arm in ('hit','word'):
        counts.clear()
        for j in np.flatnonzero(d):
            allowed=g[j]!=s[j] and g[j] not in EOS
            ctx=(bool(g[j]==c[j]),bool(pg[j]<.1))
            use=allowed and bit(counts,ctx,stream,(teacher[j]==g[j]) if sending else None)
            y[j]=g[j] if use else c2[j]
        cost('hit_bits')
    if arm=='word':
        for j in np.flatnonzero(d & (y!=g)):
            cum=cdf(z[j],[s[j],g[j],*EOS],c2[j])
            token=int(teacher[j]) if sending else int(cum.searchsorted(stream.val(25),side='right'))
            lo=int(cum[token-1]) if token else 0
            event=(lo,int(cum[token])-lo,25)
            assert event[1]>0
            if sending:stream.append(event)
            else:stream.read(*event)
            y[j]=token
        cost('word_bits')
        if sending:assert np.array_equal(y,np.where(d,teacher,s))
    assert np.array_equal(d,y!=s) and not np.isin(y[d],EOS).any()
    if sending:raw=encode(stream)
    else:stream.finish()
    return finish(y,raw)
def sha(a):return hashlib.sha256(a).hexdigest()
def dense(idx,y):
    mask=np.zeros(255534,dtype=bool);labels=np.zeros(255534,dtype='<i8')
    mask[idx]=True;labels[idx]=y
    return mask,labels
