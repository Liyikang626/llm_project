"""Measure original and replayed weights with the previous unmodified forward + kernel."""
import sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
ANCHORS = [0,1,5,10,25,50,100,200,300,382,400]
REUSED = [0,200,400]
NEW = [s for s in ANCHORS if s not in REUSED]
GRID = sorted(set(range(0,401,10)) | set(ANCHORS))

def run(mode, task, job):
    sys.path.insert(0,str(HERE.parent))
    import measure as m
    import torch
    orig = m.checkpoint
    assert mode in ('original','replay')
    steps = NEW if mode=='original' else GRID
    s = steps[task]
    m.JOBS = [('trajectory',step) for step in steps]
    m.BASE = HERE / ('original' if mode=='original' else f'replay-{job}')
    (m.BASE/'rows').mkdir(exist_ok=True, parents=True)
    lib = m.kernel
    m.kernel = lambda path:lib(HERE.parent/'partition.so')
    if mode=='replay':
        path = HERE/f'weights-{job}'/f'rope_0.1b_partial_seed42_3815steps_{job}_step{s:06}.pt'
        m.checkpoint = lambda tag,step:path
        if s in ANCHORS:
            torch.set_num_threads(6)
            old = orig('trajectory',s)
            a,b = [torch.load(f,map_location='cpu',weights_only=True,mmap=True) for f in (old,path)]
            for c in (a,b):
                assert c['step']==s and c['rope_mode']=='partial'
            assert a['training']==b['training']
            u,v = a['model'],b['model']
            assert u.keys()==v.keys() and len(u)>0
            n=neq=diff=base=mx=0
            for key,x in u.items():
                y=v[key]
                assert x.shape==y.shape and x.dtype==y.dtype
                n+=x.numel()
                neq+=int(torch.count_nonzero(x!=y))
                d=x.double()-y.double()
                diff+=float((d*d).sum())
                base+=float(x.double().square().sum())
                if d.numel(): mx=max(mx,float(d.abs().max()))
            check = dict(step=s,tensors=len(u),elements=n,different=neq,max_abs=mx,
                         relative_l2=(diff/base)**0.5,original_sha256=m.p.digest(old),
                         replay_sha256=m.p.digest(path),same_recipe=True)
            print(check,flush=True)
            (m.BASE/f'check_{s:04}.json').write_text(json.dumps(check,indent=2))
            if not neq:return
            del a,b,c,u,v,x,y,d
    with torch.inference_mode():
        m.run(task)

if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
