"""Convert row-level raw results to reproducible tables, with independent identity checks."""
import argparse,csv,io,json,math,shutil,zipfile
from pathlib import Path
import numpy as np
from samples import L,schedule,SOURCES
MODELS={'baseline':16,'full':64,'partial':16}
TAU=2*np.pi

def values(A,B,theta):
    C=np.hypot(A,B)
    phi=np.arctan2(B,A)
    phi=np.where(C==0,np.nan,np.where(phi>0,phi,phi+TAU))
    return C,phi/theta

def safe(v):
    return 'NA' if not np.isfinite(v) else float(v)

def writefile(path,columns,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)

def check(C,a,th):
    assert np.isfinite(C).all() and (C>=0).all()
    assert np.array_equal(C==0,np.isnan(a))
    assert ((C==0)|((a>0)&(a<=TAU/th))).all()

def check_vectors(data,m,pairs,F,th):
    q,k=data[m+'_q'].astype('float64'),data[m+'_k'].astype('float64')[:,:,np.arange(12)//3]
    x=np.array([int(p['distance']) for p in pairs])[:,None,None,None]
    assert q.shape==k.shape==(len(pairs),6,12,128)
    q1,q2=q[...,:F],q[...,F:2*F]
    k1,k2=k[...,:F],k[...,F:2*F]
    A=q1*k1+q2*k2
    B=q1*k2-q2*k1
    C,a=values(A,B,th)
    check(C,a,th)
    rest=(q[...,2*F:]*k[...,2*F:]).sum(-1)
    norm_err=float(abs(C-np.hypot(q1,q2)*np.hypot(k1,k2)).max())
    assert norm_err<1e-10
    score=(C*np.cos(th*(x-np.nan_to_num(a)))).sum(-1)+rest
    # Independent rotation of Q and K about their document-relative positions.
    def rotate(u,v,key):
        ang=np.array([int(p[key]) for p in pairs])[:,None,None,None]*th
        return u*np.cos(ang)-v*np.sin(ang),v*np.cos(ang)+u*np.sin(ang)
    r1,r2=rotate(q1,q2,'m_in_segment')
    t1,t2=rotate(k1,k2,'n_in_segment')
    direct=(r1*t1+r2*t2).sum(-1)+rest
    error=float(np.max(abs(score-direct)))
    assert error<1e-8
    for key,arr in [('A',A),('B',B),('C',C),('a',a),('theta',th),('rest',rest),('dot',direct)]:
        data[m+'_'+key]=arr
    return dict(max_abs_C_norm_error=norm_err,max_abs_dot_error=error,undefined_phases=int(np.isnan(a).sum()))

def load_rows(name,raw,n,pairs,F):
    meta=json.loads((raw/(name+'.json')).read_text())
    qs=[];ks=[];ids=[];sums=[];counts=[];edges=[];errs=[]
    for j,(source,row) in enumerate(schedule()[:n]):
        with np.load(raw/f'{name}_{j:03d}.npz',allow_pickle=False) as g:
            assert str(g['source'])==source and int(g['row'])==row
            b=g['boundaries']
            assert b[0]==0 and b[-1]==L and (np.diff(b)>0).all()
            d=np.diff(b)
            global_count=int((d*(d+1)//2).sum())
            t=np.maximum(0,d-513)
            local_count=global_count-int((t*(t+1)//2).sum())
            assert g['count'].tolist()==[local_count]*3+[global_count]+[local_count]*2
            assert g['sums'].shape==(6,12,3*F+1)
            assert g['ids'].tolist()==[p['pair_id'] for p in pairs if p['source']==source and int(p['row'])==row]
            qs.append(g['q']); ks.append(g['k']); ids.extend(g['ids'].tolist())
            sums.append(g['sums']); counts.append(g['count']); edges.append(b.tolist());errs.extend(g['error'].tolist())
    lookup={v:i for i,v in enumerate(ids)}
    assert len(lookup)==len(pairs)==len(ids)
    idx=[lookup[p['pair_id']] for p in pairs]
    meta['max_abs_dense_mask_mean_error']=max(errs)
    return (meta,np.concatenate(qs)[idx],np.concatenate(ks)[idx],np.stack(sums),np.stack(counts),edges)

def summary_rows(m,F,sums,N,theta,actual):
    means=sums.sum(0)/N[:,None,None]
    A,B,mean_C=[means[...,j*F:(j+1)*F] for j in range(3)]
    C,a=values(A,B,theta)
    check(C,a,theta)
    rho=np.divide(C,mean_C,out=np.full_like(C,np.nan),where=mean_C!=0)
    assert np.nanmin(rho)>=0 and np.nanmax(rho)<=1+1e-12
    for l,h,i in np.ndindex(6,12,F):
        yield [i,theta[i],C[l,h,i],safe(a[l,h,i]),m,l+1,h,h//3,A[l,h,i],B[l,h,i],mean_C[l,h,i],
               safe(rho[l,h,i]),int(N[l]),means[l,h,-1] if F==16 else 'NA',TAU/theta[i],actual[i]]

def table_archive(out,summary,probes,data):
    with zipfile.ZipFile(out/'tables.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as archive:
        def add(filename,columns,rows):
            buf=io.StringIO(newline='')
            w=csv.writer(buf); w.writerow(columns);w.writerows(rows)
            archive.writestr(filename,buf.getvalue().encode('utf-8-sig'))
        archive.write(out/'pairs.csv','pairs.csv')
        archive.write(out/'summary.csv','summary.csv')
        for m,F in MODELS.items():
            rows=[r for r in summary if r[4]==m]
            for l,h in np.ndindex(6,12):
                start=(l*12+h)*F
                add(f'summary/{m}/L{l+1}/H{h:02d}.csv',['i','theta_i','C_i','a_i'],[r[:4] for r in rows[start:start+F]])
            th=data[m+'_theta']
            A,B,C,a=[data[m+'_'+k] for k in ('A','B','C','a')]
            for p,probe in enumerate(probes):
                pid=probe['pair_id']
                add(f'fixed/{pid}/{m}.csv',['i','theta_i','C_i','a_i','layer','head','kv_head','pair_id','A_i','B_i','rest','qk_rotated_dot'],
                    ([i,th[i],C[p,l,h,i],safe(a[p,l,h,i]),l+1,h,h//3,pid,A[p,l,h,i],B[p,l,h,i],
                      data[m+'_rest'][p,l,h] if F==16 else 'NA',data[m+'_dot'][p,l,h]]
                     for l,h,i in np.ndindex(6,12,F)))

def main(raw,out,n,make_archive):
    assert 16<=n<=256 and n%4==0
    out.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(raw/'pairs_baseline.csv',out/'pairs.csv')
    with (out/'pairs.csv').open(encoding='utf-8',newline='') as f: probes=list(csv.DictReader(f))
    for p in probes:
        assert int(p['m'])-int(p['n'])==int(p['distance'])<=512
        assert 0<=int(p['n_in_segment'])<=int(p['m_in_segment'])<L
        if p['category']=='同 token 复现': assert p['q_id']==p['k_id']
    # Zero phase, reversed vector, clockwise/counterclockwise, and zero vector.
    _,edge=values(np.array([1,-1,0,0,0]),np.array([0,0,1,-1,0]),np.array([1.]))
    np.testing.assert_allclose(edge,[TAU,np.pi,np.pi/2,3*np.pi/2,np.nan],equal_nan=True)
    fixed={'pair_id':np.array([p['pair_id'] for p in probes])}
    blocks={}
    info=dict(models={},rows=n,tokens=n*L,fixed_pairs=len(probes))
    summary=[];by_source=[];rows=[];rest=[]
    for m,F in MODELS.items():
        meta,q,k,sums,counts,edges=load_rows(m,raw,n,probes,F)
        theta=np.array([100000**(-i/F) for i in range(F)])
        actual=np.array(meta['inv_freq_fp32'])
        assert np.all(theta.astype('float32')==actual)
        fixed[m+'_q']=q;fixed[m+'_k']=k
        meta.update(check_vectors(fixed,m,probes,F,theta))
        info['models'][m]=meta
        N=counts.sum(0)
        if not rows:
            info.update(visible_pairs_per_head=N.tolist(),segments=sum(len(b)-1 for b in edges))
            blocks['count']=counts
            blocks['source']=np.array([s for s,r in schedule()[:n]])
            blocks['row']=np.array([r for s,r in schedule()[:n]])
            blocks['edge_offsets']=np.cumsum([0]+[len(e) for e in edges])
            blocks['edges']=np.concatenate(edges)
            for j,(s,r) in enumerate(schedule()[:n]):
                rows.append([j,s,r,len(edges[j])-1,counts[j,0],counts[j,3],L])
        else:
            assert np.array_equal(counts,blocks['count']) and np.array_equal(np.concatenate(edges),blocks['edges'])
        blocks[m+'_sums']=sums
        summary.extend(summary_rows(m,F,sums,N,theta,actual))
        for src in SOURCES:
            ix=blocks['source']==src
            by_source.extend([r+[src] for r in summary_rows(m,F,sums[ix],counts[ix].sum(0),theta,actual)])
        if F==16:
            for l,h in np.ndindex(6,12):
                rest.append([m,l+1,h,h//3,int(N[l]),sums[:,l,h,-1].sum()/N[l]])
        print(m,'verified',meta['max_abs_dot_error'],meta['max_abs_dense_mask_mean_error'],flush=True)
    assert np.array_equal(fixed['baseline_theta'],fixed['full_theta'][::4])
    assert np.array_equal(fixed['partial_theta'],fixed['baseline_theta'])
    fields='i theta C a model layer head kv_head A B mean_C rho n_pairs rest period theta_fp32'.split()
    writefile(out/'summary.csv',fields,summary)
    writefile(out/'by_source.csv',fields+['source'],by_source)
    writefile(out/'unrotated.csv','model layer head kv_head n_pairs mean_unrotated_dot'.split(),rest)
    writefile(out/'validation_rows.csv','order source row n_segments local_pairs global_pairs input_tokens'.split(),rows)
    np.savez_compressed(out/'fixed.npz',**fixed)
    np.savez_compressed(out/'row_sums.npz',**blocks)
    (out/'metadata.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n')
    print('pairs per layer',info['visible_pairs_per_head'],'segments',info['segments'])
    if make_archive: table_archive(out,summary,probes,fixed)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--rows',type=int,default=32)
    ap.add_argument('--raw',type=Path,default=Path('raw'))
    ap.add_argument('--out',type=Path,default=Path('data'))
    ap.add_argument('--skip-archive',action='store_true')
    opt=ap.parse_args()
    main(opt.raw,opt.out,opt.rows,not opt.skip_archive)
