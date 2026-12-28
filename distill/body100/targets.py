"""Reconstruct each active target using frozen student logits and at most one packet."""
from pathlib import Path
import triton
import triton.language as tl
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import numpy as np
from body_bits import V, EOS, KEYS, code_row, dense, sha
from evaluate import features, parts

# Use the archived two-level categorical race and its original position-indexed random stream.
@triton.jit
def _gumbel(a,b):
    # uint32 words -> a high resolution tail probability. Avoid cancellation
    # in -log(1-u) for tiny u. Compute the two complements independently.
    a=a.to(tl.uint32)
    b=b.to(tl.uint32)
    unit:tl.constexpr=2.3283064365386963e-10
    u=(a.to(tl.float32)+(b.to(tl.float32)+0.5)*unit)*unit
    v=((a^0xffffffff).to(tl.float32)+((b^0xffffffff).to(tl.float32)+0.5)*unit)*unit
    e=tl.where(u<0.001,u*(1.+u*(0.5+u*(1./3.))),-tl.log(v))
    return -tl.log(e)

@triton.jit
def _mass(A,Z,V:tl.constexpr,G:tl.constexpr,L:tl.constexpr):
    pid=tl.program_id(0)
    i=pid//G
    j=(pid%G)*L+tl.arange(0,L)
    a=tl.load(A+i.to(tl.int64)*V+j,mask=j<V,other=-float("inf")).to(tl.float32)
    m=tl.max(a,0)
    lse=m+tl.log(tl.sum(tl.exp(a-m),0))
    tl.store(Z+pid,lse)
def mass(a,L):
    n,v=a.shape
    assert a.is_contiguous() and triton.next_power_of_2(L)==L
    G=triton.cdiv(v,L)
    z=torch.empty((n,G),dtype=torch.float32,device=a.device)
    _mass[(n*G,)](a,z,v,G,L,num_warps=2)
    return z

@triton.jit
def _scores(Q,POS,Groups,W,KEY,V:tl.constexpr,LEV:tl.constexpr,BS:tl.constexpr):
    pid=tl.program_id(0)
    start=tl.load(POS+pid).to(tl.int64)
    offset=start*256*65536+LEV*32768+tl.arange(0,BS//2).to(tl.int64)
    a,b,c,d=tl.randint4x(KEY,offset)
    noise=tl.interleave(_gumbel(a,b),_gumbel(c,d))
    j=tl.arange(0,BS)
    if LEV==1:
        j=j+tl.load(Groups+pid).to(tl.int32)*1024
    q=tl.load(Q+pid.to(tl.int64)*V+j,mask=j<V,other=-float("inf")).to(tl.float32)
    tl.store(W+pid*BS+tl.arange(0,BS),q+noise)
def noisy(q,perm,key,groups=None):
    lev=int(groups is not None)
    bs=1024 if lev else 256
    if not lev:q=mass(q,1024)
    n=len(q);w=torch.empty((n,bs),device='cuda')
    g=torch.as_tensor(groups.copy(),device='cuda') if lev else None
    if lev:assert len(g)==n and g.min()>=0 and g.max()<149
    _scores[(n,)](q,torch.as_tensor(perm[:n],device='cuda'),g,w,key,q.size(1),lev,bs,num_warps=4)
    vals,ii=w.sort(dim=1,stable=True,descending=True)
    return ii[:,:16].int().cpu().numpy(),(vals[:,0]-vals[:,1]).cpu().numpy()


def draw(q,positions,key):
    grp=noisy(q,positions,key)[0][:,0]
    return grp*1024+noisy(q,positions,key,grp)[0][:,0]
@torch.inference_mode()
def candidates(q,positions,key,gold,keep):
    b,v=q.shape
    assert v==V and len(gold)==len(positions)==b
    s=draw(q,positions,key)
    z=q.float()
    rows=torch.arange(b,device=z.device)
    g=torch.as_tensor(gold,device=z.device,dtype=torch.long)
    st=torch.as_tensor(s,device=z.device,dtype=torch.long)
    lp=z.log_softmax(1)
    ps=lp[rows,st].exp().cpu().numpy()
    pg=lp[rows,g].exp().cpu().numpy()
    del lp
    # r relative to a common row constant, valid even at almost unit student confidence.
    other=z.clone();other[rows,g]=-torch.inf
    odds=z[rows,g]-other.logsumexp(1)
    del other
    logits=(z/.7).log_softmax(1)
    logits[rows,g]=torch.logaddexp(logits[rows,g],odds)
    assert bool(torch.isfinite(logits).all())
    r=draw(logits,positions,key)
    eligible=~np.isin(s,EOS)
    d0=eligible & (r!=s) & ~np.isin(r,EOS)
    logits[rows,st]=-torch.inf
    logits[:,list(EOS)]=-torch.inf
    backup=draw(logits,positions,key)
    c=np.where(d0,r,backup)
    logits[rows,g]=-torch.inf
    backup2=draw(logits,positions,key)
    c2=np.where(c!=gold,c,backup2)
    table=dict(s=s,gold=gold,c=c,c2=c2,eligible=eligible,d0=d0,ps=ps,pg=pg)
    return dict(**{k:v[keep] for k,v in table.items()},z=z[torch.as_tensor(keep,device=z.device)].cpu().numpy())

@torch.inference_mode()
def distribution(net, batches):
    # The shape of the extraction and output projection is part of the public protocol.
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        h = torch.cat([features(net, x, ix).cpu() for batch in batches for x, ix, _ in parts(batch, 3072)])
    examples = [x[c:] for batch in batches for x, c, _ in batch]
    length = np.array(list(map(len, examples)))
    first = np.zeros(len(h), dtype=bool)
    first[np.cumsum(length) - length] = True
    gold = np.concatenate(examples)
    assert len(h) == len(gold) == 255534 and first.sum() == 1600
    return h, first, gold

@torch.inference_mode()
def public_table(net, frozen, k):
    h, first, gold = frozen
    pos = np.random.default_rng(KEYS[k]+718).permutation(783718)[:3200]
    pos = pos[pos < len(h)]
    keep = np.flatnonzero(~first[pos])
    q = h[pos].cuda() @ net.lm_head.weight.T
    table = candidates(q, pos, KEYS[k], gold[pos], keep)
    return pos[keep], table

def unpack(cfg, ids, table):
    arm, k = cfg['arm'], cfg['key_index']
    assert cfg['sampling_key'] == KEYS[k] and len(ids) == cfg['active_labels']
    if arm in ('self','mix'):
        payload = b''
        assert cfg['packet_sha'] is None
    else:
        path = Path(cfg['packets']).expanduser() / f'{k}_{arm}.bin'
        payload = path.read_bytes()
        assert sha(payload) == cfg['packet_sha']
    assert len(payload) == cfg['packet_bytes']
    y, blob, _ = code_row(table, KEYS[k], arm, payload=payload)
    assert payload == blob
    active, labels = dense(ids, y)
    changes = int((y != table['s']).sum())
    assert sha(active.tobytes()) == cfg['active_sha256']
    assert sha(labels.tobytes()) == cfg['labels_sha256']
    assert changes == cfg['changes_from_student']
    return active, labels

def supervision(net, cfg, batches):
    frozen = distribution(net, batches)
    ids, table = public_table(net, frozen, cfg['key_index'])
    return unpack(cfg, ids, table)
