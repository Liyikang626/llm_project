"""Tables for mean QK at each distance, and effects of changing each plane."""
from pathlib import Path
import json,csv
import numpy as np
P=Path(__file__).resolve().parent
Z=np.sqrt(128)
H=np.arange(18,24); D=np.arange(513)
def read(file):
    with (P/file).open() as f:return list(csv.DictReader(f))
def save(file,rows):
    with (P/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def t(h):return f'L02Q{h:02d}'
def load():
    info=json.loads((P/'data/metadata.json').read_text())
    allrows=read('data/validation_rows.csv')
    assert len(allrows)==32
    scores=[];prob=[];rank=[];other=[];raw=[];ns=[]
    for j,r in enumerate(allrows):
        with np.load(P/'rows'/f'{j:02d}.npz') as a,np.load(P/'raw_rows'/f'{j:02d}.npz') as b:
            for z in (a,b):
                assert str(z['source'])==r['source'] and int(z['row'])==int(r['row']) and str(z['sha'])==info['sha256']
            assert int(a['queries'])==int(b['queries'])
            ns.append(int(a['queries']));raw.append(b['values'])
            scores.append(a['sums']);prob.append(a['probs']);rank.append(a['rank']);other.append(a['stats'])
    N=sum(ns);assert N==262289
    S,B,R,O,V=[np.sum(a,axis=0)/N for a in (scores,prob,rank,other,raw)]
    err=np.max(np.abs(S[:,17]*Z-V[:,1]))
    print('lossless check, max gap in raw units',err)
    assert err<1e-4
    np.testing.assert_allclose(S[:,:17].sum(1),S[:,17],atol=1e-9)
    np.testing.assert_allclose(B.sum(2),1.,atol=1e-9)
    np.testing.assert_allclose(R.sum(2),1.,atol=1e-9)
    for r in read('scores.csv'):
        if r['label'] in [t(h) for h in H]:
            u=int(r['label'][-2:])-18; d=int(r['d'])
            actual=[float(r['rot_'+str(i)])for i in range(16)]+[float(r['nope']),float(r['total'])]
            np.testing.assert_allclose(actual,S[u,:,d],atol=1.e-4,rtol=1.e-5)
    return S,B,R,O,V,N,np.array(raw),np.array(ns),allrows
def main():
    F={(int(r['head']),int(r['i'])):r for r in read('data/rope.csv')if r['layer']=='2' and int(r['head'])>=18}
    assert len(F)==96
    save('coefficients.csv',[F[h,i] for h in H for i in range(16)])
    save('amplitudes.csv',[dict(i=i,theta=F[18,i]['theta'],period=2*np.pi/float(F[18,i]['theta']),**{f'Q{h}':F[h,i]['C'] for h in H})for i in range(16)])
    S,B,R,O,V,N,raw,ns,allrows=load()
    results=[];edits=[];decomp=[];summary=[];gaps=[];rawtable=[];check_source=[]
    modes=['actual']+[f'drop{i}' for i in range(16)]+['no_nope','keep0and7','keep0to7','keep0','keep7','nope_only','drop0and7']+[f'unrotate{i}' for i in range(16)]
    for u,h in enumerate(H):
        A,Y,C,theta,a,rho=[np.array([float(F[h,i][k]) for i in range(16)])for k in ['A','B','C','theta','a','rho']]
        assert all(int(F[h,i]['n_pairs'])==195817384 for i in range(16))
        X=D[:,None]*theta
        fixed=A*np.cos(X)+Y*np.sin(X)
        np.testing.assert_allclose(fixed,C*np.cos(X-a*theta),atol=1e-9)
        total=fixed.sum(1); p=B[u,0];y=V[u,1];unrot=V[u,0];nope=S[u,16]*Z
        for d in D:
            results.append(dict(label=t(h),d=d,queries=N,raw=y[d],pre_raw=unrot[d],actual=y[d]/Z,rope=S[u,:16,d].sum(),nope=S[u,16,d],fixed=total[d]/Z,prob=p[d],top1=R[u,0,d],
                **{f'rot_{i}':S[u,i,d] for i in range(16)},**{f'prob_drop{i}':B[u,1+i,d] for i in range(16)},**{f'top1_drop{i}':R[u,1+i,d] for i in range(16)}))
            rawtable.append(dict(label=t(h),d=d,n=N,qk=y[d],pre_rope_qk=unrot[d],rot_sum=y[d]-nope[d],nope=nope[d],fixed_rot_sum=total[d],sd_qk=np.sqrt(max(0,V[u,3,d]-y[d]**2)),
                                 sd_pre=np.sqrt(max(0,V[u,2,d]-unrot[d]**2)),**{f'rot_{i}':Z*S[u,i,d] for i in range(16)},**{f'fixed_{i}':fixed[d,i] for i in range(16)}))
        for m,name in enumerate(modes):
            b=B[u,m]
            edits.append(dict(label=t(h),mode=name,peak_d=b.argmax(),peak_mass=b.max(),self=b[0],prev=b[1],second=b[2],p7=b[7],p428=b[428],
                              top1_prev=R[u,m,1],mean_d=b@D,near_0_2=b[:3].sum(),far_65_512=b[65:].sum(),delta_p1=b[1]-p[1],tv=O[u,m,0],top_change=O[u,m,1]))
        for d in (0,2,7,8,13,428,512):
            dy=(S[u,:,1]-S[u,:,d])*Z
            gaps.append(dict(label=t(h),compare_d=d,total=dy[17],nope=dy[16],**{f'i{i}':dy[i] for i in range(16)},i1_to_6=dy[1:7].sum(),i8_to_15=dy[8:16].sum()))
        for i in range(16):
            cf=y-Z*S[u,i]
            decomp.append(dict(label=t(h),i=i,C=C[i],a=a[i],rho=rho[i],theta=theta[i],at1=S[u,i,1]*Z,gap1minus0=Z*(S[u,i,1]-S[u,i,0]),gap1minus2=Z*(S[u,i,1]-S[u,i,2]),
                    gap1minus7=Z*(S[u,i,1]-S[u,i,7]),gap1minus428=Z*(S[u,i,1]-S[u,i,428]),
                    raw_peak_drop=cf.argmax(),p1_drop=B[u,i+1,1],p1_unrotate=B[u,i+24,1],prob_peak_drop=B[u,i+1].argmax(),TV_drop=O[u,i+1,0]))
        aidx=np.argsort(y)[::-1]
        mask=(D>=3);idx=3+y[3:].argmax()
        summary.append(dict(label=t(h),main_i=C.argmax(),n=N,C_0_7_share=C[:8].sum()/C.sum(),C_0plus7_share=(C[0]+C[7])/C.sum(),
            raw_peak=aidx[0],second_peak=aidx[1],pre_peak=unrot.argmax(),fixed_peak=total.argmax(),mean_prob_peak=p.argmax(),qk0=y[0],qk1=y[1],qk2=y[2],qk7=y[7],qk428=y[428],best_ge3=idx,qk_ge3=y[idx],
            p1=p[1],top1_prev=R[u,0,1],p1_drop0=B[u,1,1],p1_drop7=B[u,8,1],p1_keep0and7=B[u,18,1],p1_keep0to7=B[u,19,1],p1_keep0=B[u,20,1],p1_keep7=B[u,21,1],p1_no_nope=B[u,17,1],
            raw_drop7=(y-Z*S[u,7]).argmax(),prob_drop7=B[u,8].argmax(),p428_drop7=B[u,8,428],p1_beats_self=V[u,5,1]))
        for src in sorted(set(r['source'] for r in allrows)):
            ok=[r['source']==src for r in allrows]
            z=raw[ok,u,1].sum(0)/ns[ok].sum()
            check_source.append(dict(label=t(h),source=src,queries=ns[ok].sum(),peak=z.argmax(),self=z[0],prev=z[1],second=z[2],d428=z[428]))
    for f,ls in [('summary',summary),('distance',results),('qk_raw',rawtable),('component_effects',decomp),('gaps',gaps),('edits',edits),('by_source',check_source)]:
        save(f+'.csv',ls)
    save('qk_by_distance.csv',[dict(d=d,**{f'Q{h}':V[u,1,d]for u,h in enumerate(H)},**{f'pre_Q{h}':V[u,0,d]for u,h in enumerate(H)})for d in D])
    for x in summary:print(x['label'],*[round(float(x[k]),4) for k in ['qk0','qk1','qk2','qk428','raw_peak','pre_peak','p1','top1_prev','raw_drop7','prob_drop7']])
if __name__=='__main__':main()
