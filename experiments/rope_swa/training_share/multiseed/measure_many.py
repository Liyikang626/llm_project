"""Use the unmodified probe and C++ reducer from the 200-step analysis for all seeds."""
from grid import HERE,HIST,EARLY,SEEDS,original,prefix
from pathlib import Path
import csv,sys,json,os,time
import numpy as np
import torch
sys.path.insert(0,str(HERE.parent))
import measure as m

def run(tag,task):
    assert tag in ('historical','prefix')
    seeds=SEEDS[1:] if tag=='historical' else SEEDS
    steps=HIST if tag=='historical' else EARLY
    seed=seeds[task//len(steps)]
    s=steps[task%len(steps)]
    folder=HERE/'stats'/tag/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/f'{s:04}.npz'
    f=(original if tag=='historical' else prefix)(seed,s)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS',12)))
    torch.set_num_interop_threads(1)
    p=m.p;p.torch=torch
    calc=m.kernel(m.BASE/'partition.so')
    if task==0:m.test(calc)
    p.rolling=calc
    ck=torch.load(f,map_location='cpu',weights_only=True,mmap=True)
    assert ck['step']==s and ck['rope_mode']=='partial'
    recipe=ck['training']
    check=dict(seed=seed,steps=3815,rope_dim=32,rope_theta=100000,global_batch=32,data_seed=42,
               world_size=4,microbatch=2,grad_accum=4,seq_len=16384,warmup=382,peak_lr=0.01,min_lr=3e-5)
    assert all(recipe[k]==v for k,v in check.items()),recipe
    del ck
    net,info=p.load_checkpoint('partial',f)
    print('start',tag,seed,s,info['sha256'],flush=True)
    if dest.exists():
        with np.load(dest,allow_pickle=False) as z:
            assert json.loads(str(z['metadata']))['sha256']==info['sha256']
        print('already complete');return
    assert (np.asarray(info['nfreq'])==16).all() and not np.asarray(info['slopes']).any()
    xs,meta=p.dataset(Path('/cfs/datasets/course-llm-pretrain/val'))
    val={k:meta[k]['sha256'] for k in xs}
    assert val==json.loads((m.ROOT/'metrics/baseline.json').read_text())['validation_sha256']
    rows=list(csv.DictReader((m.ROOT/'data/baseline/validation_rows.csv').open()))
    info.update(seed=seed,step=s,run=tag,recipe=recipe,validation=val)
    stats=[]
    for j,(src,row) in enumerate(p.schedule()[:32]):
        r=rows[j];assert r['source']==src and int(r['row'])==row
        tick=time.monotonic()
        z=p.row_pass(net,xs[src][row],[dict(m=0,n=0)],info['nfreq'],info['slopes'])
        arr=z['sums']
        assert arr.shape==(6,12,18) and np.isfinite(arr).all()
        assert np.all(arr[:,:,0]==z['count'][:,0:1]) and np.all(arr[:,:,17]==z['count'][:,1:])
        assert np.all(arr[[0,1,2,4,5],:,0]==int(r['local_pairs'])) and np.all(arr[3,:,0]==int(r['global_pairs']))
        stats.append(arr)
        print('row',j,round(time.monotonic()-tick,2),flush=True)
    out=np.stack(stats)
    np.testing.assert_allclose(out[...,1]+out[...,2],out[...,3],atol=1e-5,rtol=1e-9)
    assert (out[...,4:7]+1e-5>=np.abs(out[...,1:4])).all()
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,sums=out,metadata=json.dumps(info))
    tmp.replace(dest)
    a=out[:,[0,1,2,4,5]].sum((0,1,2))
    print('done',tag,seed,s,a[5]/(a[4]+a[5]),flush=True)
if __name__=='__main__':
    with torch.inference_mode():
        run(sys.argv[1],int(sys.argv[2]))
