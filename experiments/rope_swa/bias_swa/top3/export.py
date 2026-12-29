"""Export matched validation-pair statistics and verify phase, dimensions and provenance."""
from pathlib import Path
from collections import Counter
from statistics import median
import csv, hashlib, json, math
import numpy as np
root=Path(__file__).resolve().parent
base=root.parent
models='EDC'
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def dump(name,batch):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(batch[0]));w.writeheader();w.writerows(batch)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def collect():
    ids={'E':'191722','D':'192264','C':'184899'}
    verify=[];allfreq=[];heads=[];model_stats=[];by_layer=[]
    slope_ref={(int(r['layer']),int(r['head'])):float(r['slope']) for r in rows(base/'report/s42/parameters_final.csv') if r['mode']=='E'}
    for idx,mode in enumerate(models):
        infofile=base/'reference_C/metrics/swa16_alibi.json' if mode=='C' else base/'metrics'/mode/'s42'/f'{mode}.json'
        info=json.loads(infofile.read_text())
        path=root/'amplitudes'/f'{mode}.npz'
        assert sha(path)==(root/f'probe-193475-{idx}.log').read_text().splitlines()[-1].split()[-1]
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(str(z['metadata']))
            assert meta['mode']==mode and meta['checkpoint_sha256']==info['checkpoint_sha256']
            assert meta['validation_sha256']==info['validation_sha256'] and meta['training']['seed']==42
            assert meta['probe_sha256']==sha(root/'probe.py') and meta['validation_rows_sha256']==sha(root/'validation_rows.csv')
            assert meta['tests']['dense_sums_checked'] and meta['tests']['max_attention_abs_error']<1e-4
            assert meta['nfreq']==([16]*6 if mode=='D' else [8,8,8,16,8,8])
            assert meta['tokens']==524288 and meta['alibi']
            assert meta['slopes'][3] is None and ids[mode] in meta['checkpoint']
            n=z['counts'][:,:,0].sum(0)
            assert list(n)==[195817384]*3+[658159463]+[195817384]*2
            avg=z['sums'].sum(axis=0)/n[:,None,None]
            cm=z['common_sums'].sum(axis=0)
            np.testing.assert_allclose(avg[:,:,:16],avg[:,:,48:64]+avg[:,:,64:80],rtol=1e-9,atol=1e-9)
        out=[]
        for l in range(6):
            k=meta['nfreq'][l]
            each=[]
            for h in range(12):
                freq=[]
                s=meta['slopes'][l][h] if l!=3 else None
                if mode=='E' and l!=3: assert math.isclose(s,slope_ref[l+1,h],rel_tol=2e-7)
                for i in range(k):
                    t=100000.**(-i/16.)
                    assert math.isclose(meta['frequencies_by_layer'][l][i],t,rel_tol=1e-13)
                    a,b,mean=(float(avg[l,h,i+j]) for j in (0,16,32))
                    C=math.hypot(a,b);rho=C/mean if mean else None
                    phi=math.atan2(b,a)
                    shift=(phi if phi>0 else phi+2*math.pi)/t if C else None
                    if C:
                        assert 0<shift<=2*math.pi/t and 0<=rho<=1+1e-12
                        assert abs(C*math.cos(t*shift)-a)<1e-10 and abs(C*math.sin(t*shift)-b)<1e-10
                    freq.append(dict(model=mode,layer=l+1,head=h,kv_head=h//3,i=i,theta=t,C=C,a=shift,rho=rho,A=a,B=b,mean_C=mean,n_pairs=n[l]))
                out.extend(freq)
                key=max(freq,key=lambda x:x['C'])
                short=int(np.argmax(np.hypot(cm[l,h,:k],cm[l,h,16:16+k])))
                each.append(dict(model=mode,layer=l+1,head=h,kv_head=h//3,n_freq=k,slope=s,
                                 peak_i=key['i'],peak_C=key['C'],peak_a=key['a'],peak_rho=key['rho'],
                                 C7=freq[7]['C'],share7=freq[7]['C']/sum(x['C'] for x in freq),
                                 peak_i_common=short,peak_same=short==key['i']))
            heads.extend(each)
            by_layer.append(dict(model=mode,layer=l+1,n_freq=k,peak7=sum(a['peak_i']==7 for a in each),
                                 median_C7=median(a['C7'] for a in each),peak_0_2=sum(a['peak_i']<3 for a in each),
                                 peak_common_same=sum(a['peak_same'] for a in each)))
        if mode!='D':
            old=([d for d in rows(base/'e_slopes/frequencies.csv') if d['model']==mode] if mode=='E' else
                 rows(base.parent/'swa16/data/swa16_alibi/rope.csv'))
            old={(int(a['layer']),int(a['head']),int(a['i'])):a for a in old}
            assert len(old)==len(out)
            for key in ['A','B','C','a','rho']:
                delta=[abs(a[key]-float(old[(a['layer'],a['head'],a['i'])][key])) for a in out]
                verify.append(dict(model=mode,metric=key,max_abs=max(delta),median_abs=median(delta)))
        assert len(out)==(1152 if mode=='D' else 672)
        allfreq.extend(out)
        sw=[v for v in heads if v['model']==mode and v['layer']!=4]
        mode_row=dict(model=mode,job=ids[mode],val_loss=info['val_loss'],rows=len(out),local_heads=len(sw),
                      peak_7=sum(x['peak_i']==7 for x in sw),peak_0_2=sum(x['peak_i']<=2 for x in sw),
                      median_C7=median(x['C7'] for x in sw),stable_128=sum(x['peak_same'] for x in sw),
                      checkpoint_sha256=meta['checkpoint_sha256'])
        model_stats.append(mode_row); print(mode_row)
        print(Counter(x['peak_i'] for x in sw))
    assert len(allfreq)==2496 and len(heads)==216
    for n,z in [('frequencies.csv',allfreq),('heads.csv',heads),('by_layer.csv',by_layer),
                ('summary.csv',model_stats),('recheck.csv',verify)]:dump(n,z)
    print('verified',len(allfreq),'frequencies',len(heads),'heads')
if __name__=='__main__':collect()
