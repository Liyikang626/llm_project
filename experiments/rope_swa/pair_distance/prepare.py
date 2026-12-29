"""Join two fixed ClimbMix observations for the 19 original 0.1B checkpoints."""
from pathlib import Path
import csv,hashlib,math,json
import numpy as np

P=Path(__file__).resolve().parent
OLD=P.parent
origin=OLD/'data'
D=np.array([1,87])
modenames={'baseline':'原始 Partial RoPE','partial47172':'Partial RoPE · 4 卡','partial':'Partial RoPE · 8 卡',
        'full':'Full RoPE','nope':'全 NoPE','swa16_nope':'8 对 + NoPE','swa16_alibi':'8 对 + ALiBi',
        **{f'i7_d{d}':f'单对 i = 7 · √{d}' for d in (128,64,32,16,8,4,2,1)},
        **{f'i5678_d{d}':f'四对 i = 5–8 · √{d}' for d in (128,64,32,16)}}
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,records):
    with (P/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
def save(name,data):
    (P/name).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
def layer(indices,theta,C,a,N,divisor=128,slopes=None):
    slopes=np.zeros(12) if slopes is None else slopes
    assert C.shape==a.shape==(2,12,len(indices)) and N.shape==(2,12) and slopes.shape==(12,)
    assert np.isfinite(N).all() and np.isfinite(C).all() and np.all(C>=0)
    assert np.array_equal(~np.isfinite(a),C==0)
    assert ((C==0)|((a>0)&(a<=math.tau/theta))).all()
    return dict(i=list(map(int,indices)),theta=theta.tolist(),C=C.tolist(),a=np.where(C>0,a,None).tolist(),
                N=N.tolist(),d=int(divisor),slopes=slopes.tolist())
def zsource(m,src):
    local=src!=origin
    f=src/'fixed.npz'
    meta=json.loads((src/'metadata.json').read_text())
    if not local:meta=meta['models'][m]
    assert rows(src/'pairs.csv')[:2]==rows(origin/'pairs.csv')[:2]
    with np.load(f,allow_pickle=False) as z:
        assert list(z['pair_id'][:2])==['P001','P002']
        prefix='' if local else m+'_'
        c,a,t=[z[prefix+k][:2] if k!='theta' else z[prefix+k] for k in ('C','a','theta')]
        if not local:
            N=z[prefix+'rest'][:2] if m!='full' else np.zeros((2,6,12))
        else:
            N=z['nope_sum'][:2]+z['alibi_qk_sum'][:2]
            assert np.array_equal(z['distance'][:2],D)
        parts=[]
        err=0.
        for l in range(6):
            f0=int(z['nfreq'][l]) if local else len(t)
            idx=range(f0)
            ang=np.array([100000.**(-i/len(t)) for i in idx])
            np.testing.assert_array_equal(t[:f0],ang)
            s=z['slope'][l] if local else np.zeros(12)
            C=c[:,l,:,:f0]; A=a[:,l,:,:f0]
            layerspec=layer(idx,ang,C,A,N[:,l],128,s)
            parts.append(layerspec)
            if local:
                reconstructed=(C*np.cos(ang*(D[:,None,None]-A))).sum(-1)
                L=(reconstructed+N[:,l])/np.sqrt(128)-s*D[:,None]
                err=max(err,float(abs(reconstructed-z['rope_dot'][:2,l]).max()),float(abs(L-z['logit'][:2,l]).max()))
        assert err<1e-8
        return dict(label=modenames[m],layers=parts),dict(mode=m,sha256=meta['sha256'],source=str(f.relative_to(OLD)),max_abs_error=err if local else meta['max_abs_dot_error'])
def prepare(archive_only=False):
    pairs=rows(origin/'pairs.csv')[:2]
    for j,r in enumerate(pairs):
        assert r['pair_id']==f'P00{j+1}' and r['source']=='climbmix' and r['row']=='0' and r['m']=='95'
        assert int(r['q_id'])==23438 and int(r['k_id'])==[3061,5297][j] and int(r['m'])-int(r['n'])==D[j]==int(r['distance'])
    write('pairs.csv',pairs)
    models,checks={},{}
    for m in ['baseline','full','partial','swa16_nope','swa16_alibi']:
        src=origin if not m.startswith('swa16_') else OLD/'swa16'/'data'/m
        models[m],checks[m]=zsource(m,src)
    for m in ['baseline','partial']:
        ref,ch=zsource(m,OLD/'swa16'/'data'/m)
        assert checks[m]['sha256']==ch['sha256']
        for u,v in zip(models[m]['layers'],ref['layers']):
            for k in ['N','C','a']:
                np.testing.assert_allclose(u[k],v[k],rtol=1e-8,atol=1.e-8)
    if archive_only:return models
    new=json.loads((P/'data.json').read_text())
    extra=P/'pairs_drop78.json'
    if extra.exists():
        other=json.loads(extra.read_text())
        assert list(other)==['drop78']
        new.update(other)
        reordered={'baseline':modenames['baseline'],'drop78':'去掉 i = 7、8 · 14 对',**modenames}
        modenames.clear()
        modenames.update(reordered)
    cp={r['mode']:r['checkpoint_sha256'] for r in rows(OLD/'sparse_swa'/'checkpoints.csv')}
    if extra.exists():
        cp['drop78']=json.loads((OLD/'drop78/metrics/drop78.json').read_text())['checkpoint_sha256']
    assert set(cp)<set(modenames)
    for m,raw in new.items():
        if m in cp:assert raw['sha256']==cp[m]
        assert raw['max_abs_error']<1.e-8 and len(raw['layers'])==6
        layers=[]
        for l,b in enumerate(raw['layers']):
            ii=b['i']
            expected=([] if m=='nope' else list(range(16)) if l==3 or '_d' not in m else [7] if m.startswith('i7_') else [5,6,7,8])
            if m=='drop78' and l!=3:expected=[k for k in range(16) if k not in (7,8)]
            assert ii==expected,(m,l,ii)
            theta=np.array([100000.**(-i/16) for i in ii])
            C,a,N=[np.asarray(b[k],float) for k in ('C','a','N')]
            div=int(m.split('_d')[1]) if l!=3 and '_d' in m else 128
            layers.append(layer(ii,theta,C,a,N,div))
            r=N+(C*np.cos(theta*(D[:,None,None]-np.nan_to_num(a)))).sum(-1)
            np.testing.assert_allclose(r,b['dot'],atol=1.e-8,rtol=0)
        if m=='baseline':
            errs=[]
            for u,v in zip(models[m]['layers'],layers):
                def coeff(g):
                    z=np.array(g['C'])*np.exp(1j*np.array(g['a'])*g['theta'])
                    return np.concatenate([z,np.array(g['N'])[...,None]],axis=-1)
                errs.append(np.max(abs(coeff(u)-coeff(v))))
            print('Baseline, max |coefficient change| under 96-token prefix:',max(errs))
            assert max(errs)<0.005
            continue
        assert m not in models
        models[m]=dict(label=modenames[m],layers=layers)
        checks[m]=dict(mode=m,sha256=raw['sha256'],source=extra.name if m=='drop78' else 'data.json',max_abs_error=raw['max_abs_error'])
    assert set(models)==set(modenames)
    assert set(models)-{'drop78'}=={r['mode'] for r in rows(OLD/'sparse_swa/curves/final_ranking.csv')}
    assert len({o['sha256'] for o in checks.values()})==len(models)
    write('checkpoints.csv',[checks[m] for m in modenames])
    save('coefficients.json',{m:models[m] for m in modenames})
    print('Prepared',len(models),'models')
if __name__=='__main__':prepare()
