"""Full integer distance sweeps. A,B are fixed while d varies, only 16 rotary pairs."""
from pathlib import Path
import numpy as np,csv,json,sys,os
from collections import Counter
P=Path(__file__).resolve().parent
D=P/'data'
def read(path):
    with path.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
    with (P/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def saved():
    with np.load(D/'coeff.npz') as z:
        return [z[k] for k in ('A','B','theta','labels','reference','original_distance')]
def valid_nonrepeat():
    pairs=read(D/'pairs.csv');areas=read(D/'intervals.csv')
    keep=[];pair_flags=[]
    for q in pairs:
        def hit(t):
            return any((q['source'],q['row'])==(r['source'],r['row']) and r['cut']=='90' and int(r['start'])<=int(q[t])<int(r['stop_exclusive']) for r in areas)
        m,n=hit('m'),hit('n');keep.append(not(m or n))
        pair_flags.append(dict(**q,q_inside=int(m),k_inside=int(n),use_in_mean90=int(keep[-1])))
    write('pair_flags.csv',pair_flags)
    return np.array(keep)
def summarize(label,rows):
    v=lambda key:np.array([r[key] for r in rows])
    peak=v('d_peak');p=v('d_history_peak')
    return dict(sample=label,heads=len(rows),peak_0=int(sum(peak==0)),peak_1=int(sum(peak==1)),peak_0_or_1=int(sum(peak<=1)),
                peak_2_7=int(sum((peak>=2)&(peak<=7))),peak_8_16=int(sum((peak>=8)&(peak<=16))),peak_after_16=int(sum(peak>16)),
                peak_0_4=int(sum(peak<=4)),peak_1_history_only=int(sum(p==1)),peak_1_common512=int(sum(v('d_peak_512')==1)),
                peak_1_history512=int(sum(v('d_history_512')==1)),d1_gt0=int(sum(v('delta10')>0)),median_d_peak=float(np.median(peak)),
                avg_gap_to_peak_d1=float(np.mean(v('gap_to_1'))),median_gap_to_peak_d1=float(np.median(v('gap_to_1'))),
                within_1pct_range_of_max_at_d1=int(sum(v('gap_frac_1')<=0.01)))
def run():
    A,B,theta,names,orig,dist=saved();keep=valid_nonrepeat()
    assert keep.sum()==90 and A.shape==(110,20,24,16)
    for v in (A,B):np.testing.assert_array_equal(v[108],v[:108].mean(0))
    labels=list(names)+['mean90']
    A=np.concatenate((A,A[:108][keep].mean(0,keepdims=True)))
    B=np.concatenate((B,B[:108][keep].mean(0,keepdims=True)))
    reps=['P001','mean108','visible','mean90']
    d=np.arange(16384);angles=theta[:,None]*d
    basis=np.concatenate([np.cos(angles),np.sin(angles)],axis=0)
    results=[];layer_rows=[];all_rows=[];summaries=[];head_data=[];stats=[];maxref=0;maxavg=0
    store={k:{} for k in reps}
    pairs=read(D/'pairs.csv');peaks=np.empty((len(labels),20,24),int)
    for l in range(20):
        g=(l+1)%4==0;lim=16383 if g else 512;tag='Global' if g else 'SWA'
        ab=np.concatenate([A[:,l],B[:,l]],axis=-1)
        # Groups of 24 heads, memory-bounded even for a global layer.
        avg=np.zeros((24,lim+1));clean=np.zeros_like(avg)
        c=np.zeros(24,dtype=int);hist=np.zeros(24,dtype=int);one=np.zeros(24,dtype=int)
        for j,label in enumerate(labels):
            scores=np.einsum('hf,fd->hd',ab[j],basis[:,:lim+1])
            assert np.isfinite(scores).all()
            np.testing.assert_allclose(scores[:,0],A[j,l].sum(1),atol=1.e-11)
            if j<108:
                maxref=max(maxref,np.max(np.abs(scores[:,dist[j]]-orig[j,l])))
                avg+=scores
                if keep[j]:clean+=scores
            if label in ('mean108','mean90'):
                ref=avg/108 if label=='mean108' else clean/keep.sum()
                maxavg=max(maxavg,float(np.max(abs(ref-scores))))
            if label in reps:store[label][f'L{l+1:02d}']=scores
            ix=np.argmax(scores,axis=1);ih=np.argmax(scores[:,1:],axis=1)+1
            peaks[j,l]=ix
            if j<108:c+=(ix==1);hist+=(ih==1);one+=(ix==0)
            high=scores.max(1);low=scores.min(1)
            top2=np.partition(scores,-2,axis=1)[:,-2]
            assert np.all(high>top2)
            rows=[]
            for h,v in enumerate(scores):
                row=dict(sample=label,label=f'L{l+1:02d}Q{h:02d}',layer=l+1,head=h,kv=h//6,attention=tag,end=lim,
                     d_peak=int(ix[h]),d_history_peak=int(ih[h]),d_peak_512=int(np.argmax(v[:513])),d_history_512=int(1+np.argmax(v[1:513])),
                     f0=v[0],f1=v[1],f2=v[2],f512=v[512],delta10=v[1]-v[0],max=high[h],min=low[h],
                     gap_to_1=high[h]-v[1],gap_frac_1=(high[h]-v[1])/(high[h]-low[h]),margin=high[h]-top2[h])
                rows.append(row)
                if label in reps:
                    head_data.append(dict(**row,pairs_peak0=None,pairs_peak1=None,pairs_hist1=None))
            all_rows.extend(rows)
            if label in reps:
                layer_rows.append(dict(layer=l+1,attention=tag,**summarize(label,rows)))
        for h in range(24):
            pk=peaks[:108,l,h]
            stats.append(dict(label=f'L{l+1:02d}Q{h:02d}',layer=l+1,head=h,attention=tag,pairs=108,n0=one[h],n1=c[h],n_hist1=hist[h],
                              frac1=c[h]/108,frac_hist1=hist[h]/108,mode_d=int(np.bincount(pk).argmax()),n_mode=int(np.bincount(pk).max()),
                              **{'peak_'+k:int(peaks[labels.index(k),l,h]) for k in reps}))
    assert maxavg<1.e-9 and maxref<1.e-9
    for row in head_data:
        t=stats[(row['layer']-1)*24+row['head']];row.update(pairs_peak0=t['n0'],pairs_peak1=t['n1'],pairs_hist1=t['n_hist1'])
    for mode in reps+['individual108']:
        for kind in ('SWA','Global','all'):
            rows=[r for r in all_rows if (kind=='all'or r['attention']==kind) and (r['sample'].startswith('P') if mode=='individual108' else r['sample']==mode)]
            group=dict(attention=kind,**summarize(mode,rows));summaries.append(group)
            print(mode,kind,*(group[k] for k in ['heads','peak_0','peak_1','peak_1_history_only','peak_0_4','peak_after_16','within_1pct_range_of_max_at_d1']))
    write('peak_summary.csv',summaries);write('layers.csv',layer_rows)
    write('heads.csv',head_data);write('stability.csv',stats);write('pair_peaks.csv',[r for r in all_rows if r['sample'].startswith('P')])
    for k,v in store.items():np.savez(P/f'curves_{k}.npz',**v)
    print('Raw pairs at original d max abs err',maxref,'curve means max abs err',maxavg)
    meta=dict(max_ref_error=float(maxref),max_mean_error=maxavg,shapes_swa=[24,513],shapes_global=[24,16384],n_pairs=108,kept=int(keep.sum()))
    (P/'checks.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':run()
