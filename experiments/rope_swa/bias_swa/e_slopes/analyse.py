"""Compare original and matched 0.1B Partial RoPE frequencies with E ALiBi slopes."""
from pathlib import Path
import csv,json,math,hashlib
from collections import Counter
import numpy as np
from scipy.stats import spearmanr
here=Path(__file__).resolve().parent
bias=here.parent
root=bias.parent
def read(p):
    with p.open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def write(name,records):
    with (here/name).open('w',newline='',encoding='utf-8') as f:
        out=csv.DictWriter(f,fieldnames=records[0].keys())
        out.writeheader()
        out.writerows(records)
layers=[1,2,3,5,6]
keys=[(l,h) for l in layers for h in range(12)]
init=np.array(json.loads((bias/'runs/E/s42/191722/recipe.json').read_text())['initial_slopes'])
assert len(init)==12
p={(int(x['layer']),int(x['head'])):float(x['slope']) for x in read(bias/'report/s42/parameters_final.csv') if x['mode']=='E'}
assert set(p)==set(keys)
step_log=json.loads((bias/'runs/E/s42/191722/bias.jsonl').read_text().splitlines()[-1])
assert step_log['step']==3815
eta=np.asarray(step_log['params']).reshape(5,12)
final=init[None,:]*np.exp(eta)
np.testing.assert_allclose(final.ravel(),[p[k] for k in keys],rtol=1e-12)
time=np.arange(513,dtype=float)
den=(time-256)@(time-256)
sources={}
def read_legacy(group,rows):
    z=np.full((6,12,16,3),np.nan)
    for r in rows:
        l,h,i=int(r['layer']),int(r['head']),int(r['i'])
        assert int(r['n_pairs'])==(658159463 if l==4 else 195817384)
        z[l-1,h,i]=[float(r[k]) for k in ['A','B','mean_C']]
        assert math.isclose(math.hypot(*z[l-1,h,i,:2]),float(r['C']),rel_tol=1e-9)
    assert np.isfinite(z).all()
    sources[group]=z
read_legacy('original',[x for x in read(root/'data/summary.csv') if x['model']=='baseline'])
read_legacy('ref47172',[x for x in read(root/'window_sweep/frequencies.csv') if x['sample']=='visible' and x['window']=='512'])
def fetch(m):
    with np.load(here/f'amplitudes/{m}.npz') as f:
        meta=json.loads(str(f['metadata']))
        counts=f['counts'].sum(0)[:,0]
        assert list(counts)==[195817384]*3+[658159463]+[195817384]*2
        assert meta['checkpoint_sha256']==json.loads((bias/f'metrics/{m}/s42/{m}.json').read_text())['checkpoint_sha256']
        assert meta['nfreq']==([16]*6 if m=='A' else [8,8,8,16,8,8])
        if m=='E':
            np.testing.assert_array_equal(meta['eta'],eta)
            np.testing.assert_allclose(np.asarray([meta['slopes'][l-1] for l in layers]),final,rtol=2e-7)
        sums=f['sums'].sum(0)
        z=sums[:,:,:48].reshape(6,12,3,16).transpose(0,1,3,2)/counts[:,None,None,None]
        sources[m]=z
        reduced=f['common_sums'].sum(0)[:,:,:48].reshape(6,12,3,16).transpose(0,1,3,2)
        return np.hypot(reduced[...,0],reduced[...,1])
def active(m,l):return 8 if m=='E' and l!=4 else 16
def corr(x,y):
    if len(set(x))<=1 or len(set(y))<=1:return None
    return float(spearmanr(x,y).statistic)
def center(x):
    x=np.asarray(x).reshape(5,12)
    return (x-x.mean(axis=0,keepdims=True)-x.mean(axis=1,keepdims=True)+x.mean()).ravel()
def partial(x,y):
    a=center(x);b=center(y)
    if min(a.std(),b.std())<1.e-12:return None
    return float(np.corrcoef(a,b)[0,1])
def analyse():
    common={m:fetch(m) for m in ['A','E']}
    results=[];freq=[];details={}
    for l in range(1,7):
        for h in range(12):
            sw=l!=4
            sl=p.get((l,h))
            base=dict(layer=l,head=h,kv=h//3,type='SWA' if sw else 'Global',
                      initial=init[h] if sw else None,final=sl,ratio=sl/init[h] if sw else None,
                      log_ratio=math.log(sl/init[h]) if sw else None,delta=sl-init[h] if sw else None,
                      bias_at_512=-512*sl if sw else None,half_distance=math.log(2)/sl if sw else None)
            for m,z in sources.items():
                entries=[]
                for i,(a,b,mean) in enumerate(z[l-1,h,:active(m,l)]):
                    theta=100000**(-i/16)
                    mag=math.hypot(a,b);ph=math.atan2(b,a)
                    shift=(ph if ph>0 else ph+2*math.pi)/theta if mag>0 else None
                    y=(a*np.cos(theta*time)+b*np.sin(theta*time))/math.sqrt(128)
                    sfit=-float((time-256)@y)/den if sw else None
                    f=dict(model=m,layer=l,head=h,i=i,theta=theta,A=a,B=b,C=mag,a=shift,
                           rho=mag/mean if mean else None,linear_slope=sfit)
                    entries.append(f);freq.append(f)
                q=max(entries,key=lambda f:f['C'])
                extra={'peak_i':q['i'],'theta':q['theta'],'peak_C':q['C'],'peak_a':q['a'],'peak_rho':q['rho'],
                       'peak_sfit':q['linear_slope'],'C7':entries[7]['C'],'sfit7':entries[7]['linear_slope'],
                       'total_sfit':sum(v['linear_slope'] for v in entries) if sw else None,
                       'C7_share':entries[7]['C']/sum(v['C'] for v in entries)}
                if m in common:extra['peak_common128']=int(np.argmax(common[m][l-1,h,:active(m,l)]))
                base.update({m+'_'+k:v for k,v in extra.items()})
            results.append(base)
    sw=[d for d in results if d['type']=='SWA']
    write('all_layers.csv',results)
    write('frequencies.csv',freq)
    write('slopes.csv',[{k:d[k] for k in ['layer','head','initial','final','ratio','delta','original_peak_i','A_peak_i','E_peak_i','ref47172_peak_i','half_distance','bias_at_512']} for d in sw])
    ls=[]
    for l in layers+[0]:
        batch=[d for d in sw if not l or d['layer']==l]
        tmp=np.array([d['ratio'] for d in batch])
        row=dict(layer=l or 'all',n=len(batch),increased=int((tmp>1).sum()),decreased=int((tmp<1).sum()),median_ratio=float(np.median(tmp)),median_final=float(np.median([d['final'] for d in batch])),initial_final_rank=corr([d['initial'] for d in batch],[d['final'] for d in batch]))
        for m in sources: row[m+'_n7']=sum(d[m+'_peak_i']==7 for d in batch)
        print(row)
        ls.append(row)
    write('layer_stats.csv',ls)
    stats=[];groups=[]
    for m in sources:
        print(m,Counter(d[m+'_peak_i'] for d in sw))
        if m in common:print('peak stable for d<=128',sum(d[m+'_peak_common128']==d[m+'_peak_i'] for d in sw))
        for field in ['peak_i','theta','peak_C','peak_sfit','C7','C7_share','sfit7','total_sfit']:
            xs=[d[m+'_'+field] for d in sw]
            stat=dict(model=m,metric=field,spearman_initial=corr(xs,[d['initial'] for d in sw]),spearman_final=corr(xs,[d['final'] for d in sw]),spearman_ratio=corr(xs,[d['ratio'] for d in sw]),pearson_net_head_layer_vs_log_s=partial(xs,[d['log_ratio'] for d in sw]))
            stats.append(stat)
            if field in ['peak_i','peak_sfit','C7','sfit7']:print(field,' '.join('%.3f'%v if v is not None else '-' for v in list(stat.values())[2:]))
        for i in sorted(set(d[m+'_peak_i'] for d in sw)):
            batch=[d for d in sw if d[m+'_peak_i']==i]
            grp=dict(model=m,peak_i=i,n=len(batch),min_s=min(d['final'] for d in batch),median_s=np.median([d['final'] for d in batch]),max_s=max(d['final'] for d in batch),median_ratio=np.median([d['ratio'] for d in batch]))
            groups.append(grp)
    write('correlations.csv',stats);write('groups.csv',groups)
    for d in sw:
        print('%s %02d %.7f %.3fx   %d %d %d C7 %6.2f %6.2f'%(d['layer'],d['head'],d['final'],d['ratio'],d['original_peak_i'],d['A_peak_i'],d['E_peak_i'],d['A_C7'],d['E_C7']))
if __name__=='__main__':analyse()
