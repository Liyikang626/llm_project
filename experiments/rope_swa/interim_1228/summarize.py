"""Cross-check 20 logged trajectories and 18 re-evaluations for the Dec 28 snapshot."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
out=Path(__file__).resolve().parent
base=out.parent

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def write(name,rows):
    with (out/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

labels={'nope':'全 NoPE','full':'Full RoPE','partial47172':'Partial · 四卡 47172','baseline':'Partial · 原始 baseline',
        'partial':'Partial · 八卡 34639','swa16_alibi':'SWA 保留 0–7 ＋ ALiBi','swa16_nope':'SWA 保留 0–7 ＋ NoPE',
        'drop78':'SWA 去掉 7、8 后重训'}
for k,t,ds in [('i7','7',[128,64,32,16,8,4,2,1]),('i5678','5–8',[128,64,32,16])]:
    for d in ds:
        labels[f'{k}_d{d}']=f'SWA 只留 {t}，除以 √{d}'
logs=read(base/'drop78/all_val_loss.csv')
assert set(logs[0])=={'step',*labels} and [int(r['step']) for r in logs]==[*range(200,3801,200),3815]
ref='partial47172'
assert all(min(labels,key=lambda m:float(r[m]))=='swa16_alibi' for r in logs)
order=sorted(labels,key=lambda m:float(logs[-1][m]))
tables={}
id0=None
hash0=None
meta={}
for m in order:
    if m in {'nope','full'}:continue
    folder='sparse_swa' if m.startswith('i') else 'swa16' if m in {'partial','swa16_nope','swa16_alibi'} else 'drop78'
    p=base/folder/'metrics'/f'{m}.csv'
    rows=read(p)
    j=json.loads(p.with_suffix('.json').read_text())
    assert j['model']==m and j['rows_sha256']==hashlib.sha256(p.read_bytes()).hexdigest()
    thisid=[(r['source'],r['row'],int(r['valid_tokens'])) for r in rows]
    if not id0:
        id0=thisid
        hash0=j['validation_sha256']
    assert id0==thisid and j['validation_sha256']==hash0
    assert len(id0)==256 and sum(v[-1] for v in id0)==4189795
    tables[m]=np.array([float(r['nll_sum']) for r in rows])
    assert abs(tables[m].sum()/4189795-j['val_loss'])<1.e-10
    meta[m]=j
assert len(tables)==18
cnt=np.array([z[-1] for z in id0])
rng=np.random.default_rng(42)
I=np.concatenate([rng.integers(start,end,(10000,end-start)) for start,end in [(0,128),(128,192),(192,256)]],axis=1)
weights=cnt[I].sum(axis=1)
stats=[]
for m in order:
    tr=float(logs[-1][m])
    rec=dict(rank=order.index(m)+1,mode=m,label=labels[m],val_loss_step3815=tr,
             delta_logged_vs_47172=tr-float(logs[-1][ref]),
             lower_than_47172=sum(float(r[m])<float(r[ref]) for r in logs),
             lower_than_original=sum(float(r[m])<float(r['baseline']) for r in logs),
             wins=sum(min(labels,key=lambda k:float(r[k]))==m for r in logs))
    if m in tables:
        v=tables[m]-tables[ref]
        lo,hi=np.percentile(v[I].sum(axis=1)/weights,[2.5,97.5])
        keys=('climbmix','megamath-web-pro','swallowcode-v2')
        rec.update(reload=meta[m]['val_loss'],reload_delta_vs_47172=v.sum()/cnt.sum(),
                   low95=lo,high95=hi,lower_rows=int((v<0).sum()),
                   **{s:meta[m]['by_source'][s]['val_loss'] for s in keys})
    stats.append(rec)
    print(m,*(f'{rec[k]:.6f}' if k in rec else '-' for k in ('val_loss_step3815','delta_logged_vs_47172','reload','low95','high95')),rec['lower_than_47172'])
write('ranking.csv',stats)
lines=['| 排名 | 训练配置 | 第 3815 步 | 相对四卡 Partial | 低于四卡对照的次数 | 复评差值的 95% 区间 |','|---:|---|---:|---:|---:|---:|']
for r in stats:
    ci=f"[{r['low95']:+.6f}, {r['high95']:+.6f}]" if r['mode']!=ref and 'reload' in r else '—'
    n=f"{r['lower_than_47172']} / 20" if r['mode']!=ref else '—'
    lines.append(f"| {r['rank']} | {r['label']} | {r['val_loss_step3815']:.6f} | {r['delta_logged_vs_47172']:+.6f} | {n} | {ci} |")
(out/'README.md').write_text((out/'source.md').read_text().replace('[[TABLE]]','\n'.join(lines)))
