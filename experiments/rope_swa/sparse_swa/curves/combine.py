"""Merge logged validation losses only. Reject mismatched checkpoints or duplicates."""
from pathlib import Path
import csv, math, json
from collections import Counter
ROOT=Path(__file__).resolve().parent
steps=list(range(200,3801,200))+[3815]
def read(path):
    with path.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    assert [int(r['step']) for r in rows]==steps
    return {k:[float(r[k]) for r in rows] for k in rows[0] if k!='step'}
def save(name,rows):
    with (ROOT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def main():
    losses=read(ROOT.parent/'history.csv')
    assert len(losses)==15
    yesterday=read(ROOT/'yesterday.csv')
    for m in ('baseline','swa16_nope'):
        assert losses[m]==yesterday[m]
    losses['swa16_alibi']=yesterday['swa16_alibi']
    vals=json.loads((ROOT/'historical.json').read_text())
    for m,obj in vals.items():
        assert obj['config']['rope_mode']==m and [s for s,v in obj['history']]==steps
        losses[m]=[v for s,v in obj['history']]
    assert yesterday['partial']==losses['partial']
    assert losses['partial47172']==read(ROOT.parent/'references/partial47172_history.csv')['val_loss']
    assert len(losses)==19 and len({tuple(v) for v in losses.values()})==19
    assert all(0<v<5 and math.isfinite(v) for vs in losses.values() for v in vs)
    for m in ('swa16_nope','swa16_alibi'):
        old=ROOT.parents[1]/'swa16/runs'/m
        if old.is_dir():
            f,=old.glob('*/train.jsonl')
            records=[json.loads(line) for line in f.read_text().splitlines()]
            assert [(r['step'],r['val/loss']) for r in records if 'val/loss' in r]==list(zip(steps,losses[m]))
    with (ROOT.parent/'checkpoints.csv').open() as f:
        job={r['mode']:r['job'] for r in csv.DictReader(f)}
    job.update({k:v['job'] for k,v in vals.items()})
    job['swa16_alibi']=184899
    order=sorted(losses,key=lambda k:losses[k][-1])
    ref=losses['partial47172'][-1]
    save('all_val_loss.csv',[dict(step=s,**{k:losses[k][t] for k in order}) for t,s in enumerate(steps)])
    save('final_ranking.csv',[dict(rank=j+1,mode=k,job=job[k],val_loss=losses[k][-1],delta_vs_partial47172=losses[k][-1]-ref,
                                 validations_won=sum(losses[k][t]==min(v[t] for v in losses.values()) for t in range(len(steps)))) for j,k in enumerate(order)])
    print('19 curves, 380 validation points')
    print('Lowest loss counts:',Counter(min(losses,key=lambda k:losses[k][t]) for t in range(len(steps))))
    for t in range(9,len(steps)):
        print(steps[t],*(round(1e3*(losses[k][t]-losses['partial47172'][t]),3) for k in order[:6]))
if __name__=='__main__':main()
