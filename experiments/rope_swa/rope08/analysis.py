"""Cross-check measurements and summarize 0.8B Partial RoPE peaks by layer type and corpus."""
from pathlib import Path
import csv, io, json, math, zipfile
import numpy as np
from build_viewer import load

ROOT=Path(__file__).resolve().parent
D=ROOT/'data'
THETA=100000.**(-np.arange(16)/16)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def save(p,cols,rows):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(cols.split());w.writerows(rows)

def polar(x,y):
    phi=np.arctan2(y,x)
    return np.hypot(x,y),np.where((x==0)&(y==0),np.nan,np.where(phi>0,phi,phi+math.tau)/THETA)

def check(x,y):
    np.testing.assert_allclose(x,y,atol=3e-9,rtol=1e-10,equal_nan=True)

def tensor(rows,key,nheads=24,nlayers=20):
    a=np.full((nlayers,nheads,16),np.nan)
    for r in rows:
        a[int(r['layer'])-1,int(r['head']),int(r['i'])]=float(r[key]) if r[key]!='NA' else np.nan
    assert len(rows)==a.size and (key=='a' or np.isfinite(a).all())
    return a

def by_layer(C,label):
    layers=np.arange(C.shape[0])+1
    peak=C.argmax(-1)
    for kind,mask in [('SWA',layers%4!=0),('Global',layers%4==0)]:
        values=C[mask]
        p=peak[mask]
        counts=np.bincount(p.flatten(),minlength=16)
        yield [label,kind,p.size,int(counts[7]),counts[7]/p.size,int((p<8).sum()),values[...,7].mean(),
               values[...,:8].sum()/values.sum(),int(counts.argmax()),*counts.tolist()]

def analyze():
    load(D)
    md=json.loads((D/'metadata.json').read_text())
    assert md['num_parameters']==792892928 and md['global_layers']==[4,8,12,16,20]
    assert md['max_abs_logit_error']<1e-8 and md['max_abs_dense_mean_error']<1e-10
    assert max(md['reference_rel_l2'].values())<1e-4
    assert (md['tokens'],md['segments'],md['rows'])==(524288,634,32)
    manifest=read(D/'validation_rows.csv')
    assert sum(int(r['global_pairs']) for r in manifest)==658159463
    assert sum(int(r['local_pairs']) for r in manifest)==195817384
    for name in ['pairs.csv','validation_rows.csv']:
        old=ROOT.parent/'data'/name
        if old.exists(): assert read(old)==read(D/name)
    matrix=read(D/'rope.csv')
    A,B,C,a,n,mean=[tensor(matrix,k) for k in ['A','B','C','a','n_pairs','mean_C']]
    check(C,polar(A,B)[0]);check(a,polar(A,B)[1])
    assert np.all(np.isfinite(C)) and np.all(C>=0)
    records=read(D/'by_source.csv')
    totals=np.zeros_like(A)
    terms=np.zeros((3,*A.shape))
    contrasts=list(by_layer(C,'all'))
    for source in ['climbmix','megamath-web-pro','swallowcode-v2']:
        block=[r for r in records if r['source']==source]
        W=tensor(block,'n_pairs')
        X,Y=tensor(block,'A'),tensor(block,'B')
        sc,sa=polar(X,Y)
        check(sc,tensor(block,'C'));check(sa,tensor(block,'a'))
        totals+=W
        terms+=W[None,...]*np.stack([X,Y,tensor(block,'mean_C')])
        contrasts+=list(by_layer(sc,source))
    check(totals,n);check(terms/n,np.stack([A,B,mean]))
    with np.load(D/'fixed.npz') as raw:
        p=raw['C']*np.exp(1j*np.nan_to_num(raw['a'])*THETA)
        contrasts+=list(by_layer(abs(p.mean(axis=0)),'fixed108'))
    save(D/'source_peaks.csv','sample attention heads peak_7 rate_7 peak_0_7 mean_C7 share_0_7 most_common_i '+' '.join(f'peak_{i}_count' for i in range(16)),contrasts)
    for r in contrasts:print(*r[:4],'top i',r[8], 'mean C7 %.4f'%r[6], 'share %.1f%%'%(100*r[7]))
    layers=read(D/'layers.csv')
    assert len(layers)==20
    for i,r in enumerate(layers):
        c=C[i]
        assert int(r['heads_peak_7'])==(c.argmax(-1)==7).sum()
        assert int(r['peak_i_sum_over_heads'])==c.mean(0).argmax()
        check(float(r['mean_C7']),c[:,7].mean())
    print('layer, n7, mean C7, i of max mean C, most common i')
    for i,c in enumerate(C):
        print(i+1,(c.argmax(-1)==7).sum(),round(c[:,7].mean(),2),c.mean(0).argmax(),np.bincount(c.argmax(-1)).argmax())
    for i,r in enumerate(read(D/'peaks.csv')):
        l,h=divmod(i,24)
        assert int(r['peak_i'])==C[l,h].argmax()
        check(float(r['peak_C']),C[l,h].max())
    assert len(read(D/'peaks.csv'))==480
    # Same spatial-curve check as for the earlier 0.1B probe. Keep content means fixed.
    d=np.arange(513)
    x=THETA[:,None]*d
    rho=tensor(matrix,'rho')
    phase7=[]
    for l,h in np.ndindex(20,24):
        wave=A[l,h,7]*np.cos(x[7])+B[l,h,7]*np.sin(x[7])
        phase7.append([l+1,h,'Global' if l%4==3 else 'SWA',a[l,h,7],rho[l,h,7],
                       wave[0],wave[-1],wave[0]-wave[-1],int(wave.argmax()),int(wave.argmin())])
    save(D/'phase7.csv','layer head attention a7 rho7 term_0 term_512 delta_0_minus_512 argmax_0_512 argmin_0_512',phase7)
    profiles=[]
    for l,h in np.ndindex(20,24):
        if l%4==3:continue
        waves=A[l,h,:,None]*np.cos(x)+B[l,h,:,None]*np.sin(x)
        total=waves.sum(0)
        peak=int(total.argmax())
        omit=(total[None,:]-waves).argmax(1)
        profiles.append([l+1,h,peak,*omit.tolist()])
    save(D/'window_effect.csv','layer head peak_all '+' '.join(f'peak_drop_{i}' for i in range(16)),profiles)
    z=np.asarray(profiles)
    print('Peak shifts from near half to far half on removing each frequency',((z[:,2,None]<256)&(z[:,3:]>=256)).sum(axis=0))

def csv_archive():
    with np.load(D/'fixed.npz',allow_pickle=False) as raw:
        f=dict(raw)
    cols=['pair_id','layer','head','kv_head','distance','nope_sum','rope_dot','logit']
    cols.extend([f'{key}_{j}' for key,s,e in [('C',0,16),('a',0,16),('qk',32,128)] for j in range(s,e)])
    with zipfile.ZipFile(D/'fixed_csv.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        z.write(D/'pairs.csv','pairs.csv')
        z.writestr('theta.csv','i,theta\n'+''.join(f'{i},{v}\n' for i,v in enumerate(THETA)))
        for p,pid in enumerate(f['pair_id']):
            buf=io.StringIO();w=csv.writer(buf);w.writerow(cols)
            for l,h in np.ndindex(20,24):
                k=p,l,h
                w.writerow([pid,l+1,h,h//6,f['distance'][p],f['nope_sum'][k],f['rope_dot'][k],f['logit'][k],
                            *f['C'][k],*f['a'][k],*f['qk'][k][32:]])
            z.writestr(f'{pid}.csv',buf.getvalue())

if __name__=='__main__':
    analyze()
    csv_archive()
