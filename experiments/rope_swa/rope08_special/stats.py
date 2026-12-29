"""Build CSV tables for the 0.8B head study from the raw forward measurements."""
import numpy as np,hashlib,csv,json
from pathlib import Path
P=Path(__file__).resolve().parent
def read(name):
    with (P/name).open() as f:return list(csv.DictReader(f))
def write(name,rows):
    with (P/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def sha(f):
    return hashlib.sha256((P/f).read_bytes()).hexdigest()
META=json.loads((P/'data/metadata.json').read_text())
HEADS={r['label']:r for r in read('screen.csv')}
FREQ={ (int(r['layer']),int(r['head']),int(r['i'])):r for r in read('data/rope.csv')}
MODES=['actual','drop_peak','unrotate','drop7','drop_nope']
FEATURES=['repeat','after_repeat','next_match','doc_start']
def waves(l,h):
    r=[FREQ[l,h,i] for i in range(16)]
    a,b,t=map(lambda k: np.array([float(z[k]) for z in r]),['A','B','theta'])
    d=np.arange(513)[:,None]
    return (a*np.cos(t*d)+b*np.sin(t*d))/np.sqrt(128)
def attention():
    src_file='attention_by_source.npz'
    assert sha(src_file) in next(P.glob('combine-*.log')).read_text()
    with np.load(P/src_file) as z:
        assert str(z['sha'])==META['sha256']
        D,A,G=[z[k] for k in ('dist','aux','content')]
        sources=list(z['sources'])
    assert D.shape==(3,20,24,6,514) and A.shape==(3,20,24,2,5,13)
    assert np.isfinite(A).all() and np.isfinite(D).all()
    np.testing.assert_array_equal(G[:,:,1:],np.repeat(G[:,:,:1],23,axis=2))
    raw=[];all_heads=[];by_src=[];comp=[];profile=[];focus=[]
    for n,name in enumerate([*sources,'all']):
        d,a,g=([v[n] for v in (D,A,G)] if name!='all' else [v.sum(axis=0) for v in (D,A,G)])
        for tag,spec in HEADS.items():
            l,h=int(spec['layer']),int(spec['head'])
            loc=l%4!=0
            meta=dict(label=tag,layer=l,head=h,kv_head=h//6,peak_i=int(spec['peak_i']))
            long=a[l-1,h,1]
            short=a[l-1,h,0]
            nlong=int(long[0,0])
            nany=int(short[0,0])
            obs=long/long[:,:1];alt=short/short[:,:1]
            dist=d[l-1,h]/nlong;occ=g[l-1,h]/nlong
            assert np.max(abs(dist.sum(-1)-1))<1e-7
            p=dist[0]
            np.testing.assert_allclose(p[:2],obs[0,6:8],rtol=1e-9,atol=1e-10)
            base=dict(**meta,source=name,n_full_history=nlong,n_all=nany,peak_distance_bin=int(p.argmax()),
                      peak_distance_mass=p.max(),self=p[0],prev=p[1],mass_0_2=p[:3].sum(),mass_0_8=p[:9].sum(),
                      mass_8_16=p[8:17].sum(),mass_9_16=p[9:17].sum(),mass_17_64=p[17:65].sum(),
                      mass_65_plus=p[65:].sum(),mean_distance=obs[0,1],entropy=obs[0,2],top_prob=obs[0,5],
                      prev_is_top=obs[0,8],all_prev=alt[0,7],all_self=alt[0,6],all_prev_top=alt[0,8])
            for i,m in enumerate(MODES[1:],1):
                base[m+'_tv']=obs[i,3];base[m+'_change']=obs[i,4]
                base[m+'_prev']=obs[i,7];base[m+'_mean_distance']=obs[i,1]
            for j,k in enumerate(FEATURES):
                base[k]=obs[0,9+j]
                base[k+'_matched']=p@occ[j] if loc else ''
            by_src.append(base)
            if name!='all':continue
            all_heads.append(base)
            for i,m in enumerate(MODES):
                pp=dist[i]
                comp.append(dict(**meta,mode=m,mean_distance=obs[i,1],entropy=obs[i,2],tv=obs[i,3],
                        argmax_change=obs[i,4],mean_top_prob=obs[i,5],self=pp[0],prev=pp[1],prev_is_top=obs[i,8],
                        mass_0_8=pp[:9].sum(),mass_8_16=pp[8:17].sum(),mass_17_64=pp[17:65].sum(),mass_65_plus=pp[65:].sum(),
                        peak_distance_bin=int(pp.argmax()),peak_distance_mass=pp.max(),mean_all=alt[i,1],tv_all=alt[i,3],
                        argmax_change_all=alt[i,4],prev_all=alt[i,7]))
            if not loc:continue
            w=waves(l,h);s=w.sum(1);i=meta['peak_i']
            drop=s-w[:,i]
            shape=dict(**meta,curve_peak=s.argmax(),peak_term_distance=w[:,i].argmax(),
                  without_peak=drop.argmax(),without_7=(s-w[:,7]).argmax(),
                  curve_max=s.max(),curve_peak_minus_self=s.max()-s[0],
                  mean_attention_peak=int(p.argmax()),top1_distance_mode=int(dist[5].argmax()),
                  top1_distance_mode_freq=dist[5].max(),mass_on_curve_peak=p[s.argmax()])
            raw.append(shape)
            if spec['peak_i']!='7' or l in [2,5,7]:
                for j in range(513):
                    profile.append(dict(label=tag,d=j,**{m:dist[k,j] for k,m in enumerate(MODES)},
                          top1=dist[5,j],curve=s[j],peak_term=w[j,i],term7=w[j,7],without_peak=drop[j]))
            if (l,h) in [(5,18),(2,21)]:
                for j in range(16):
                    focus.append(dict(**meta,i=j,C=FREQ[l,h,j]['C'],a=FREQ[l,h,j]['a'],rho=FREQ[l,h,j]['rho'],
                        curve_peak_without=(s-w[:,j]).argmax(),**{f'd{k}':w[k,j] for k in [0,1,2,6,8,12,16,29,30,428,486]}))
    assert len(raw)==360 and len(all_heads)==480
    write('attention.csv',all_heads);write('attention_sources.csv',by_src)
    write('counterfactuals.csv',comp);write('geometry.csv',raw);write('profiles.csv',profile);write('components.csv',focus)
    print('Queries',all_heads[0]['n_all'],all_heads[0]['n_full_history'],all_heads[72]['n_full_history'])
def losses():
    files=sorted((P/'intervention').glob('row_*.csv'))
    assert len(files)==12
    records=[read(f) for f in files]
    modes=[r['mode'] for r in records[0]]
    assert len(set(modes))==len(modes)==24 and modes[0]=='baseline'
    nll=[];counts=[];allrows=[];src=[]
    for group in records:
        assert [r['mode'] for r in group]==modes
        c=int(group[0]['valid_tokens'])
        counts.append(c)
        src.append(group[0]['source'])
        values=[]
        for r in group:
            assert r['checkpoint_sha256']==META['sha256'] and r['script_sha256']==sha('intervene.py')
            assert r['validation_sha256']==META['validation_sha256'][r['source']]
            assert int(r['input_tokens'])==2048 and int(r['valid_tokens'])==c
            val=float(r['nll_sum']);values.append(val)
            assert abs(val/c-float(r['val_loss']))<1e-11
            assert abs((val-values[0])/c-float(r['delta_loss']))<1e-11
            allrows.append(r)
        nll.append(values)
    assert len(set((g[0]['source'],g[0]['row']) for g in records))==12
    nll=np.array(nll);counts=np.array(counts);src=np.array(src)
    assert np.isfinite(nll).all()
    rng=np.random.default_rng(1357)
    sources=['climbmix','megamath-web-pro','swallowcode-v2']
    for s in sources:assert (src==s).sum()==4
    idx=np.concatenate([rng.choice(np.flatnonzero(src==s),size=(10000,4)) for s in sources],axis=1)
    deltas=nll-nll[:,:1]
    lo,hi=np.percentile(deltas[idx].sum(1)/counts[idx].sum(1)[:,None],[2.5,97.5],axis=0)
    lines=[]
    for j,m in enumerate(modes):
        dm=deltas[:,j]
        lines.append(dict(mode=m,targets=counts.sum(),loss=nll[:,j].sum()/counts.sum(),
                     delta=dm.sum()/counts.sum(),low95=lo[j],high95=hi[j],positive_rows=(dm>0).sum(),
                     **{s:dm[src==s].sum()/counts[src==s].sum() for s in sources}))
    write('loss_rows.csv',allrows);write('loss_summary.csv',lines)
    print('NLL',counts.sum(),lines[0]['loss'])
if __name__=='__main__':
    import sys
    if '--loss' not in sys.argv:attention()
    if '--attention' not in sys.argv:losses()
