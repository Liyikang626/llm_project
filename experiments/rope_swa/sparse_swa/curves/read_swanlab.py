"""Run with llmenv on llm-head and save stdout as historical.json."""
from pathlib import Path
import json, yaml, hashlib
from swanlab.proto.swanlab.record.v1.record_pb2 import Record
from swanlab.sdk.internal.core_python.store import DataStoreReader

root=Path.home()/'projects/assignment-3/rope_01b_src'
def get(mode,run,dim,job):
    path,=(root/'swanlog').glob(f'run-*-{run}/run-{run}.swanlab')
    conf=yaml.safe_load((path.parent/'files/config.yaml').read_text())
    expect=dict(rope_mode=mode,rope_dim=dim,rope_theta=100000,seed=42,data_seed=42,
                seq_len=16384,global_batch=32,world_size=8,microbatch=2,grad_accum=2,
                steps=3815,warmup=382,peak_lr=0.01,min_lr=3.e-5)
    assert all(conf[k]['value']==v for k,v in expect.items())
    reader=DataStoreReader()
    reader.open(path)
    pts=[]
    for data in reader:
        if b'val/loss' not in data:continue
        rec=Record.FromString(data)
        if rec.HasField('scalar') and rec.scalar.key=='val/loss':
            pts.append([rec.scalar.step,rec.scalar.value.number])
    reader.close()
    assert [s for s,v in pts]==[*range(200,3801,200),3815],pts
    return dict(run=run,job=job,source=str(path.relative_to(root)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                config=expect,history=pts)
if __name__=='__main__':
    print(json.dumps({m:get(m,r,d,j) for m,r,d,j in [('partial','k4bbgay8',32,34639),
                    ('nope','yxlct2e8',0,34567),('full','esf5hm4g',128,34641)]},indent=2))
