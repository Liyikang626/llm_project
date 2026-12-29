"""Frozen score differences, leave-one-source-out fit of one rotary term and matched loss checks."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
P=Path(__file__).resolve().parent
F=P.parent/'rope08_fixed'
def read(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def write(n,rows):
    with (P/n).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def key(r):return r['source'],int(r['row'])
def loss_check():
    repeats={key(r) for r in read(P.parent/'val_repetition/flagged.csv')}
    orig=json.loads((F/'data/metadata.json').read_text())['validation_sha256']
    results=[]
    for model in ('swa16_nope','swa16_alibi','partial47172'):
        p=P.parent/('swa16/metrics' if model!='partial47172' else 'window_sweep/reference')/model
        meta=json.loads(p.with_suffix('.json').read_text())
        assert meta['validation_sha256']==orig and hashlib.sha256(p.with_suffix('.csv').read_bytes()).hexdigest()==meta['rows_sha256']
        r=read(p.with_suffix('.csv'))
        assert len({key(t)for t in r})==len(r)==256
        for label,g in [('all',r),('kept',[t for t in r if key(t) not in repeats]),('flagged',[t for t in r if key(t) in repeats])]:
            s=sum(float(t['nll_sum']) for t in g);n=sum(int(t['valid_tokens']) for t in g)
            results.append(dict(model=model,sample=label,rows=len(g),valid_tokens=n,loss=s/n))
            print(model,label,len(g),round(s/n,7))
    write('loss.csv',results)
loss_check()
z=np.load(F/'data/coeff.npz')
sel=np.arange(1,21)%4!=0
A,B=[z[t][:,sel].reshape(110,360,16)for t in ('A','B')]
S=z['theta'][:,None]*np.arange(513)
C=np.cos(S);D=np.sin(S)
score=lambda a,b:np.einsum('hi,id->hd',a,C)+np.einsum('hi,id->hd',b,D)
def term(a,b,i):return a[:,i,None]*C[i]+b[:,i,None]*D[i]
def head(i):return 'L%02dQ%02d'%(np.flatnonzero(sel)[i//24]+1,i%24)
mask=np.array([r['use_in_mean90']=='1'for r in read(F/'pair_flags.csv')])
summary=[];parts=[];details=[]
for label,a,b in [('visible',A[109],B[109]),('mean108',A[108],B[108]),('mean90',A[:108][mask].mean(0),B[:108][mask].mean(0))]:
    raw=score(a,b)
    with np.load(F/f'curves_{label}.npz') as u:
        np.testing.assert_allclose(raw,np.vstack([u[k]for k in u.files if int(k[1:])%4]),atol=1e-10)
    p=raw.argmax(1)
    for what,u,v in [('d1_minus_d0',[1],[0]),('d0_minus_d512',[0],[512]),('first32_minus_last32',range(32),range(481,513))]:
        gap=a*(C[:,u].mean(1)-C[:,v].mean(1))+b*(D[:,u].mean(1)-D[:,v].mean(1))
        val=abs(gap).sum(0);share=val/val.sum()
        np.testing.assert_allclose(gap.sum(1),raw[:,u].mean(1)-raw[:,v].mean(1),atol=1e-10)
        for i in range(16):
            parts.append(dict(sample=label,metric=what,i=i,absolute_share=share[i],mean_signed=gap[:,i].mean(),most_heads=int((abs(gap).argmax(1)==i).sum())))
        print(label,what,'0-2',round(share[:3].sum(),4),'7',round(share[7],4))
    for edit,rm in [('original',[]),('drop7',[7]),('drop012',[0,1,2]),('drop8to15',list(range(8,16)))]:
        x=raw-sum(term(a,b,i)for i in rm)
        q=x.argmax(1);near=x[:,:5].argmax(1)
        r=dict(sample=label,edit=edit,n=360,original_d1=int((p==1).sum()),all_d1=int((q==1).sum()),
            kept_d1=int(((p==1)&(q==1)).sum()),kept_d1_within0_4=int(((p==1)&(near==1)).sum()),
            kept_F1_gt_F0=int(((p==1)&(x[:,1]>x[:,0])).sum()),d1_to_far=int(((p==1)&(q>=256)).sum()),
            near_to_far=int(((p<256)&(q>=256)).sum()))
        print(tuple(r.values()));summary.append(r)
        for h in range(360):details.append(dict(sample=label,edit=edit,head=head(h),original_peak=p[h],peak=q[h],peak_0_4=near[h],d1_minus_d0=x[h,1]-x[h,0]))
write('frozen.csv',summary);write('bands.csv',parts);write('heads.csv',details)
src=np.array([r['source']for r in read(F/'pair_flags.csv')]);records=[]
for sample,ok in [('all108',np.ones(108,dtype=bool)),('filtered90',mask)]:
    for s in sorted(set(src)):
        train=(src!=s)&ok;test=(src==s)&ok
        aa,bb=A[:108][train].mean(0),B[:108][train].mean(0)
        mu7=term(aa,bb,7)
        # Least-squares monotone linear distance penalty, up to an irrelevant per-query constant.
        axis=np.arange(513,dtype=float)-256
        beta=np.minimum(0,(mu7*axis).sum(1)/(axis**2).sum())
        linear=beta[:,None]*axis
        for j in np.flatnonzero(test):
            v=score(A[j],B[j]);pk=v.argmax(1);f=term(A[j],B[j],7)
            for name,x in [('no7',v-f),('linear7',v-f+linear),('mean7',v-f+mu7),('mean_all',score(aa,bb))]:
                err=(x-v)/np.sqrt(128);err-=err.mean(1,keepdims=True)
                q=x.argmax(1)
                records.append(dict(sample=sample,source=s,pair='P%03d'%(j+1),mode=name,n_train=sum(train),n=360,
                    centered_mse=np.mean(err**2),peak_match=np.mean(q==pk),peak_within1=np.mean(abs(q-pk)<=1),half_match=np.mean((q<256)==(pk<256))))
write('transfer.csv',records)
for g in ['all108','filtered90']:
 for e in ['no7','linear7','mean7','mean_all']:
    r=[v for v in records if v['mode']==e and v['sample']==g]
    print(g,e,len(r),'rmse',np.sqrt(np.mean([v['centered_mse']for v in r])),*[round(np.mean([v[k]for v in r]),4) for k in ('peak_match','peak_within1','half_match')])
