from stats import *
from collections import defaultdict
R=defaultdict(list)
files=list(sorted((P/'repeat').glob('*.csv')))
assert len(files)==32
for f in files:
    for r in read(f):
        for s in [r['source'],'all']:
            R[(r['label'],r['mode'],r['kind'],s)].append(r)
obs={(r['label'],r['source']):r for r in read('attention_sources.csv')}
rows=[];err=0
for (tag,mode,kind,s),v in R.items():
    n=sum(int(r['count']) for r in v)
    stats={k:sum(float(r[k])*int(r['count']) for r in v)/n for k in list(v[0])[6:]}
    if kind=='all' and mode=='actual':
        a=obs[tag,s]
        assert n==int(a['n_full_history'])
        for k,h in [('same','repeat'),('after','after_repeat'),('prev','prev'),('band','mass_8_16')]:
            err=max(err,abs(stats[k]-float(a[h])))
    rows.append(dict(label=tag,mode=mode,kind=kind,source=s,n=n,**stats))
assert err<1e-4,err
print('Max difference to independent attention code',err)
write('repeat_stats.csv',rows)
