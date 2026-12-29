"""Add the fixed-slope control and test the common set of eight frequency candidates."""
from analyse import *
source=root/'swa16/data/swa16_alibi'
assert json.loads((source/'metadata.json').read_text())['sha256']==json.loads((bias/'reference_C/metrics/swa16_alibi.json').read_text())['checkpoint_sha256']
c=read(source/'rope.csv')
ch=read(source/'heads.csv')
sw=[r for r in read(here/'all_layers.csv') if r['type']=='SWA']
fq=read(here/'frequencies.csv')
ranks=[]
for d in sw:
    l,h=d['layer'],d['head']
    def head(r):return l==r['layer'] and h==r['head']
    x=[a for a in c if head(a)]
    assert len(x)==8 and all(int(a['n_pairs'])==195817384 for a in x)
    assert float(next(a['slope'] for a in ch if head(a)))==float(d['initial'])
    q=max(x,key=lambda a:float(a['C']))
    a8=max([a for a in fq if a['model']=='A' and head(a) and int(a['i'])<8],key=lambda a:float(a['C']))
    r={k:d[k] for k in ['layer','head','initial','final','ratio','original_peak_i','A_peak_i','E_peak_i','A_C7','E_C7','E_C7_share']}
    r.update(A_peak_0_to_7=a8['i'],C_peak_i=q['i'],C_C7=next(a['C'] for a in x if a['i']=='7'))
    ranks.append(r)
write('control.csv',ranks)
for x,y in [('A_peak_i','final'),('A_peak_0_to_7','final'),('C_peak_i','initial'),('E_peak_i','initial'),('E_peak_i','final')]:
    print(x,y,corr([int(d[x]) for d in ranks],[float(d[y]) for d in ranks]))
ranks.sort(key=lambda x:float(x['final']))
cuts=[]
for k in range(0,60,20):
    a=ranks[k:k+20]
    cuts.append(dict(rank_min=k+1,rank_max=k+20,low=a[0]['final'],high=a[-1]['final'],
                 n7=sum(t['E_peak_i']=='7' for t in a),
                 n012=sum(int(t['E_peak_i'])<=2 for t in a),
                 median_C7=np.median([float(t['E_C7']) for t in a]),
                 median_C7_share=np.median([float(t['E_C7_share']) for t in a])))
write('tertiles.csv',cuts); print(cuts)
print('medians',*[np.median([float(t[v+'_C7']) for t in sw]) for v in ('A','E')])
print('less',sum(float(t['A_C7'])>float(t['E_C7']) for t in sw))
