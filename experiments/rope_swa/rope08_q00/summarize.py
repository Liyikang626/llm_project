"""Aggregate complete-window scores. All layer and head names follow the checkpoint study."""
from pathlib import Path
import numpy as np,csv,math,json,sys
P=Path(__file__).resolve().parent
LABELS=[f'L{l:02d}Q{h:02d}' for l in range(1,21) for h in range(6 if l==1 else 1)]
def read(name):
    with open(P/name) as f:return list(csv.DictReader(f))
def write(name,rows):
    with open(P/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def name(r):return 'L%02dQ%02d'%(int(r['layer']),int(r['head']))
def coeff():
    data=read('data/rope.csv')
    labels={h:[] for h in LABELS}
    for r in data:
        if name(r) in labels:labels[name(r)].append(r)
    summary=[];mx=[]
    for lab,rs in labels.items():
        rs.sort(key=lambda r:int(r['i']))
        assert [int(r['i']) for r in rs]==list(range(16))
        for r in rs:
            theta,C,a,A,B=[float(r[t]) for t in ('theta','C','a','A','B')]
            assert 0<theta*a<=2*np.pi and abs(C*np.cos(theta*a)-A)<1e-8 and abs(C*np.sin(theta*a)-B)<1.e-8
            summary.append(dict(label=lab,**r))
        mx.append(dict(label=lab,**{'C'+r['i']:r['C'] for r in rs}))
    write('coefficients.csv',summary);write('amplitudes.csv',mx)
    details=[]
    for h in range(24):
        sub=[r for r in data if int(r['head'])==h and r['layer']=='1']
        z=np.array([float(r['A'])*np.cos(float(r['theta'])*np.arange(513))+float(r['B'])*np.sin(float(r['theta'])*np.arange(513)) for r in sub])
        main=max(sub,key=lambda r:float(r['C']))
        r7=next(r for r in sub if int(r['i'])==7)
        details.append(dict(label=name(main),kv=main['kv_head'],main=main['i'],C7=r7['C'],a7=r7['a'],B7=r7['B'],rho7=r7['rho'],template_peak=z.sum(0).argmax()))
    write('layer1_templates.csv',details)
    return labels
def sample(nm):
    rng=np.random.default_rng(2767)
    return np.concatenate([rng.multinomial(n,np.ones(n)/n,size=4000) for n in nm],axis=1)
def measures():
    labels=coeff();order=read('data/validation_rows.csv')
    bysrc={};stats=[];ns=[];q01=[];parts=[];shift=[]
    info=json.loads((P/'data/metadata.json').read_text())
    for j,r in enumerate(order):
        with np.load(P/f'rows/{j:02d}.npz') as a:
            src=r['source']
            assert str(a['source'])==src and int(a['row'])==int(r['row']) and str(a['sha'])==info['sha256']
            if src not in bysrc:bysrc[src]={}
            edges=a['edges'];n=int(a['queries']);assert n==np.maximum(np.diff(edges)-512,0).sum()
            ns.append(n);stats.append(a['stats']);q01.append(a['L01Q01'])
            for label in LABELS:
                s=a[label];by=bysrc[src]
                if label not in by:by[label]=np.zeros((16384 if int(label[1:3])%4==0 else 513,26))
                by[label][:len(s)]+=s
                assert s[0,0]==s[512,0]==n
                if label=='L04Q00':assert int(s[:,0].sum())==sum((b-512)*(b+513)//2 for b in np.diff(edges) if b>512)
            parts.append(np.stack([a[h][:513,1] for h in LABELS]))
    N=sum(ns);assert N==262289
    totals={lab:sum(v[lab] for v in bysrc.values()) for lab in LABELS}
    stats=np.sum(stats,0);summary=[];by=[];edits=[];repeat=[];terms=[]
    fields=['self','prev','p0_16','p65_plus','mean_d','same','self_top','prev_top','same_top','has_same','self_and_has','self_top_and_has','n_same_avg','p150_250','top_weight','n_keys']
    modes=['original','drop_nope','only_nope','unrotate','drop7','drop6']+[f'drop_i{i}' for i in range(16)]
    with open(P/'qk.csv','w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['label','layer','head','d','n','raw','pre_raw','nope','rope','prob','top']+[f'rot_{i}' for i in range(16)])
        for u,lab in enumerate(LABELS):
            l,h=int(lab[1:3]),int(lab[-2:])
            a=totals[lab];a=a[a[:,0]>0];n=a[:,0];x=a[:,1]/n
            assert np.max(abs(a[:,1]-a[:,3]-a[:,10:].sum(1))/n)<1e-9
            prob,top=a[:,4]/N,a[:,5]/N
            assert abs(prob.sum()-1)<1.e-9 and abs(top.sum()-1)<1.e-9 and abs((a[0,1]-a[0,2])/N)<1.e-4
            v=np.column_stack((a[:,1:4]/n[:,None],(a[:,1]-a[:,3])/n,prob,top,a[:,10:]/n[:,None]))
            wr.writerows([lab,l,h,d,int(n[d]),*v[d].tolist()] for d in range(len(n)))
            peak=max(labels[lab],key=lambda r:float(r['C']))
            for op,mo in enumerate(modes[:(22 if u==1 else 6) if l==1 else 1]):
                keys=dict(zip(fields,stats[u,op]/N))
                edits.append(dict(label=lab,mode=mo,**keys))
            k=stats[u,0]/N
            assert abs(k[0]-prob[0])<1.e-9 and abs(k[4]-(prob*np.arange(len(n))).sum())<1.e-7
            d=int(x[:513].argmax());j=int(x[1:513].argmax()+1)
            summary.append(dict(label=lab,type='Global' if l%4==0 else 'SWA',i=peak['i'],C=peak['C'],a=peak['a'],rho=peak['rho'],d_peak_512=d,d_peak_excl_self=j,qk0=x[0],qk1=x[1],qk2=x[2],qk_peak_512=x[d],qk_peak_excl_self=x[j],gap=x[d]-np.partition(x[:513],-2)[-2],d_prob=prob.argmax(),d_prob_excl_self=prob[1:].argmax()+1,d_top=top.argmax(),p_max=prob.max(),p_over512=prob[513:].sum(),d_max=len(n)-1,n_tail=int(n[-1]),top_max=top.max(),same_matched=(prob*(a[:,6]/n)).sum(),**dict(zip(fields,k))))
            for src,val in bysrc.items():
                b=val[lab];y=b[:513,1]/b[0,0];w=b[:,4]/b[0,0]
                by.append(dict(label=lab,source=src,n=int(b[0,0]),d_peak=y.argmax(),d_peak_excl_self=y[1:].argmax()+1,qk0=y[0],qk1=y[1],qk_max=y.max(),d_prob=w.argmax(),d_prob_excl_self=w[1:].argmax()+1,mean_d=(w*np.arange(len(w))).sum(),p65_plus=w[65:].sum(),same=b[:,8].sum()/b[0,0]))
            if l==1:
                for di,r in enumerate(a[1:],1):
                    repeat.append(dict(label=lab,d=di,n=int(n[di]),n_same=int(r[6]),qk_same=r[7]/r[6] if r[6] else '',qk_diff=(r[1]-r[7])/(r[0]-r[6]),p_same=r[8]/N,p_diff=(r[4]-r[8])/N,top_same=r[9]/N))
                for di in (0,1,16,22,34,j,65,128,203,256,384,428,493,512):
                    if any(t['label']==lab and t['d']==di for t in terms):continue
                    row=v[di]
                    terms.append(dict(label=lab,d=di,raw=row[0],pre_raw=row[1],nope=row[2],rope=row[3],i6=row[12],i7=row[13],i9=row[15],other_rope=row[3]-row[12]-row[13]-row[15],prob=row[4],top=row[5]))
    write('summary.csv',summary);write('source.csv',by);write('edits.csv',edits);write('repeats.csv',repeat);write('terms.csv',terms)
    # Paired within-source row bootstrap. Peak selected anew within each bootstrap.
    ids=[j for s in bysrc for j,r in enumerate(order) if r['source']==s]
    w=sample([sum(r['source']==s for r in order) for s in bysrc])
    W=w/np.einsum('ij,j->i',w,np.asarray(ns)[ids])[:,None]
    p=np.stack(parts)[ids];confidence=[]
    for u,lab in enumerate(LABELS):
        y=np.einsum('ij,jk->ik',W,p[:,u,:])
        pk=y.argmax(1);ref=summary[u]['d_peak_512']
        delta=y[:,ref]-np.delete(y,ref,1).max(1)
        confidence.append(dict(label=lab,peak=ref,share=(pk==ref).mean(),gap_low=np.quantile(delta,.025),gap_high=np.quantile(delta,.975),D0_D1_low=np.quantile(y[:,0]-y[:,1],.025),D0_D1_hi=np.quantile(y[:,0]-y[:,1],.975)))
    write('confidence.csv',confidence)
    r1=np.stack(q01)[ids]
    nc=[]
    for key,vals in [('raw',r1[:,:,1]),('rope',r1[:,:,1]-r1[:,:,3]),('nope',r1[:,:,3]),('prob',r1[:,:,4])]:
        y=np.einsum('ij,jk->ik',W,vals)
        for j,k in [(0,16),(16,34),(16,203),(34,203)]:
            delta=y[:,j]-y[:,k]
            nc.append(dict(metric=key,d1=j,d2=k,delta=(vals[:,j].sum()-vals[:,k].sum())/N,low=np.quantile(delta,.025),high=np.quantile(delta,.975)))
    write('Q01_gaps.csv',nc)
    errs=[]
    for r in read('data/prior_scores.csv'):
        row=totals[r['label']][int(r['d'])]/N
        errs.extend(abs(np.r_[row[1],row[3],row[10:]]-np.array([float(r[g]) for g in ['total','nope']+[f'rot_{i}' for i in range(16)]])*128**.5))
    print('prior scaled vs raw max abs error',max(errs),'N',N,'longest',summary[8]['d_max'])
    assert max(errs)<.001
    print('QK means, counts, decompositions, probabilities, d=0 and legacy sample all passed.')
if __name__=='__main__':measures()
