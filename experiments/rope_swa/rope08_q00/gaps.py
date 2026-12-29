from summarize import *
data={}
with open(P/'qk.csv') as f:
    for r in csv.DictReader(f):
        if int(r['d'])<2:data.setdefault(r['label'],[]).append(r)
rows=[]
for h in LABELS:
    a,b=data[h]
    def diff(t):return float(b[t])-float(a[t])
    delta=diff('raw')-diff('pre_raw')
    v={t:diff(t) for t in ['raw','pre_raw','nope','rope']+[f'rot_{j}'for j in range(16)]}
    rows.append(dict(label=h,**v,current_rotation=delta,flip=int(v['raw']*v['pre_raw']<0)))
    print(h,'  '.join('%+.3f'%x for x in (v['raw'],v['pre_raw'],delta,v['nope'],v['rope'],v['rot_7'])),rows[-1]['flip'])
write('d1_minus_d0.csv',rows)
