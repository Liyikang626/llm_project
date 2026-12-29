"""Check the individual measurements and provenance, archive sufficient statistics only."""
from pathlib import Path
import csv, sys, json
import numpy as np
from probe_steps import HERE, ANCHORS, GRID, REUSED

def main(job):
    replay = HERE/f'replay-{job}'
    values,metadata,checks = [],[],[]
    with np.load(HERE.parent/'aggregates.npz',allow_pickle=False) as old:
        oldmeta = json.loads(str(old['metadata']))
        oldsum = old['sums']
    root = HERE.parent.parent
    if not (root/'probe.py').exists():
        root = root/'swa16'
    with (root/'data/baseline/validation_rows.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==32
    expected = np.array([[int(r['global_pairs' if l==3 else 'local_pairs']) for l in range(6)] for r in rows])
    np.testing.assert_equal(expected.sum(0),[195817384]*3+[658159463]+[195817384]*2)
    for run,steps,sub in [('original47172',ANCHORS,HERE/'original'),('replay',GRID,replay)]:
        for step in steps:
            reuse=False
            if run=='replay' and step in ANCHORS:
                check = json.loads((replay/f'check_{step:04d}.json').read_text())
                checks.append(check)
                assert check['step']==step and check['same_recipe'] and check['elements']>0
                i = ANCHORS.index(step)
                assert check['original_sha256']==metadata[i]['sha256']
                reuse = check['different']==0
            if reuse:
                assert check['max_abs']==0 and check['relative_l2']==0
                info = dict(metadata[i],file=f'rope_0.1b_partial_seed42_3815steps_{job}_step{step:06d}.pt',
                            sha256=check['replay_sha256'])
                stats = values[i]
                source = 'same_weights_as_47172'
            elif run=='original47172' and step in REUSED:
                idx = next(j for j,x in enumerate(oldmeta) if x['step']==step and x['run']=='trajectory')
                info,stats=oldmeta[idx],oldsum[idx]
                source = 'previous_measurement'
            else:
                folder = sub/'rows'/f'trajectory_{step:04d}'
                info = json.loads((folder/'info.json').read_text())
                assert info['run']=='trajectory'
                stats = np.stack([np.load(folder/f'{j:02}.npy',allow_pickle=False) for j in range(32)])
                source = 'measured'
            if run=='replay' and step in ANCHORS:
                assert check['replay_sha256']==info['sha256']
            assert info['step']==step and info['model']=='partial'
            for key in ('recipe','training','frequencies','slopes','nfreq','validation','qk_precision','aggregation_precision'):
                assert info[key]==oldmeta[0][key], key
            assert stats.shape==(32,6,12,18) and np.isfinite(stats).all()
            assert np.all(stats[:,:,:,0]==expected[:,:,None])
            np.testing.assert_allclose(stats[...,1]+stats[...,2],stats[...,3],atol=1e-5,rtol=1e-9)
            assert np.all(stats[...,4:7]+1e-5>=np.abs(stats[...,1:4]))
            assert np.all(stats[...,7:10]>=stats[...,10:13]-1e-4)
            assert np.all(stats[...,6]<=stats[...,4]+stats[...,5]+1e-5)
            metadata.append(dict(info,run=run,source=source))
            values.append(stats)
            print(run,step,source,flush=True)
    assert len(metadata)==56 and len(checks)==11
    np.savez_compressed(HERE/'early.npz',sums=np.stack(values),metadata=json.dumps(metadata),
                        checks=json.dumps(checks),rows=json.dumps(rows),replay_job=job)
    print('Verified 11 original and 45 replay steps.')
if __name__=='__main__':
    main(int(sys.argv[1]))
