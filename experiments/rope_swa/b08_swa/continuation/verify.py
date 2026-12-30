"""Validate the complete B08 run after independent re-evaluation."""
from pathlib import Path
import hashlib
import csv
import json
import math
import numpy as np

def main():
    run,metrics=Path("run"),Path("metrics")
    rec=json.loads((run/"recipe.json").read_text())
    train=[json.loads(line) for line in (run/"train.jsonl").read_text().splitlines()]
    val=[r for r in train if 'val/loss' in r]
    assert rec['seed']==rec['data_seed']==42 and rec['world_size']==8
    assert [r["step"] for r in train]==list(range(1,15261))
    assert [r["step"] for r in val]==[*range(200,15261,200),15260]
    assert train[-1]["train/total_input_tokens"]==16001269760
    assert all(math.isfinite(r["train/loss"]) for r in train)
    assert all(math.isfinite(r["val/loss"]) for r in val)
    actual=json.loads((metrics/'B08.json').read_text())
    assert actual['valid_tokens']==4189795 and actual["rows"]==256
    assert actual['rows_sha256']==hashlib.sha256((metrics/'B08.csv').read_bytes()).hexdigest()
    assert abs(val[-1]["val/loss"]-actual["val_loss"]) < 1e-5
    snapshots={r['step']:r for r in map(json.loads,(run/'bias.jsonl').read_text().splitlines())}
    with (metrics/'val_curve.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['step','input_tokens','val_loss'])
        for row in val:
            writer.writerow([row['step'],row['train/total_input_tokens'],row['val/loss']])
    with (metrics/'slopes.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['step','layer','head','initial','log_multiplier','slope'])
        for row in val:
            step=row['step']
            obs=snapshots[step]
            logscale=np.asarray(obs['params'])[:,:,0]
            slopes=np.asarray(obs['slopes'])
            assert slopes.shape==logscale.shape==(15,24) and np.isfinite(slopes).all() and (slopes>0).all()
            np.testing.assert_allclose(slopes,np.exp(logscale)*rec['initial_slopes'],rtol=1e-5)
            for t,l in enumerate(rec['local_layers']):
                for h,s0 in enumerate(rec['initial_slopes']):
                    writer.writerow([step,l,h,s0,logscale[t,h],slopes[t,h]])
    print("77 validation points, 360 slopes per point and B08 checkpoint verified",actual["val_loss"])

if __name__=="__main__":
    main()
