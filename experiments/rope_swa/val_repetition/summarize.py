from pathlib import Path
import csv,json,hashlib,collections
import numpy as np
from scan import CONFIGS,L
P=Path(__file__).resolve().parent
def read(name):
    with open(P/name) as h:return list(csv.DictReader(h))
def write(name,rows):
    with open(P/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def key(r):return r['source'],int(r['row'])
SOURCES={'climbmix':128,'megamath-web-pro':64,'swallowcode-v2':64}
rows=[];runs=[];areas=[];diagnostics=[]
previous={key(r):r for r in read('data/prior32.csv')}
for source,count in SOURCES.items():
    for row in range(count):
        q,rr=json.loads((P/f'out/{source}_{row:03d}.json').read_text())
        assert key(q)==(source,row)
        if key(q) in previous:
            old=previous[key(q)]
            assert int(old['n'])==q['full_n'] and abs(float(old['share'])-q['full_ratio'])<1e-12 and int(old['d'])==q['full_d']
        q['in_earlier_32']=int(key(q) in previous)
        q['valid']=L-q['eod']
        for cut in [90,100]:
            seq=[r for r in rr if r['cut']==cut]
            mask=np.zeros(L,dtype=bool)
            for r in seq:
                a,b,d=r['start'],r['stop'],r['lag']
                assert r['doc_start']<=a<b<=r['doc_stop'] and b-a>=max(1024,3*d)
                mask[a:b]=True
                if cut==100:assert r['pairs']==r['matches']
            assert mask.sum()==q[f'span_1024_{cut}']
            for a,b in np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2):
                areas.append(dict(source=source,row=row,cut=cut,start=a,stop_exclusive=b,length=b-a))
            win=min(seq,key=lambda v:(-v['length'],v['lag'])) if seq else None
            q[f'longest_d_{cut}']=win['lag'] if win else None
            q[f'longest_len_{cut}']=win['length'] if win else 0
            q[f'coverage_{cut}']=mask.mean()
        rows.append(q);runs+=rr
assert len(rows)==256 and len(previous)==sum(r['in_earlier_32'] for r in rows)==32
assert sum(r['valid'] for r in rows)==4189795
write('all_rows.csv',rows)
write('flagged.csv',[r for r in rows if r['span_1024_90']])
write('intervals.csv',areas)
write('runs.csv',runs)
out=[];old_stats=[]
for src in [*SOURCES,'all','previous32']:
    g=[r for r in rows if src=='all' or r['source']==src or (src=='previous32' and r['in_earlier_32'])]
    N=len(g)*L
    for width,cut in CONFIGS:
        tag=f'{width}_{cut}'
        spans=[r['span_'+tag] for r in g]
        copies=sum(r['copy_'+tag] for r in g)
        out.append(dict(source=src,min_length=width,min_similarity=cut,rows=len(g),input_tokens=N,
            hit_rows=sum(v>0 for v in spans),half_rows=sum(v*2>=L for v in spans),
            almost_whole_rows=sum(v*10>=L*9 for v in spans),
            span=sum(spans),span_fraction=sum(spans)/N,copies=copies,copy_fraction=copies/N))
    for thresh in (.25,.5,.8,.9,.95,.99):
        h=[r for r in g if r['full_ratio']>=thresh]
        old_stats.append(dict(source=src,at_least=thresh,n=len(g),hits=len(h),fraction=len(h)/len(g),row_ids=' '.join(str(r['row'])for r in h)))
write('summary.csv',out);write('previous_rule.csv',old_stats)
for r in out:
    if r['min_length']==1024 and r['min_similarity'] in [90,100]:print(r['source'],r['min_similarity'],r['hit_rows'],r['almost_whole_rows'],r['span'],r['copies'],round(r['span_fraction']*100,5),round(r['copy_fraction']*100,5))
by={key(r):r for r in rows};valref={int(r['window']):float(r['val_loss']) for r in read('data/windows_ref.csv')}
dig=json.loads((P/'data/metadata.json').read_text())['validation_sha256']
loss=[];modelrows=[]
for w in [128,256,384,512,768,1024,1536,2048,'original_baseline']:
    label='partial47172' if w==512 else 'baseline' if type(w)==str else 'w'+str(w)
    base=P/'data/loss'/label;meta=json.loads(base.with_suffix('.json').read_text())
    assert meta['validation_sha256']==dig and hashlib.sha256(base.with_suffix('.csv').read_bytes()).hexdigest()==meta['rows_sha256']
    data=read(base.with_suffix('.csv'))
    assert len(data)==len(by) and {key(t)for t in data}==set(by)
    for t in data:
        assert int(t['valid_tokens'])==by[key(t)]['valid']
    def agg(tt):
        k=sum(int(t['valid_tokens'])for t in tt)
        return sum(float(t['nll_sum'])for t in tt)/k
    whole=agg(data)
    assert abs(whole-meta['val_loss'])<1e-9
    if type(w)==int:assert abs(whole-valref[w])<1e-9
    for name,flag in [('near',lambda t:t['span_1024_90']>0),('exact',lambda t:t['span_1024_100']>0),('near_half',lambda t:t['span_1024_90']>=8192)]:
        bad=[t for t in data if flag(by[key(t)])];keep=[t for t in data if not flag(by[key(t)])]
        mm=[t for t in keep if t['source']=='megamath-web-pro'];weight=meta['by_source']['megamath-web-pro']['valid_tokens']/meta['valid_tokens']
        rewt=whole+(agg(mm)-meta['by_source']['megamath-web-pro']['val_loss'])*weight
        loss.append(dict(window=w,excluded=name,n_drop=len(bad),n_keep=len(keep),loss_all=whole,loss_drop_rows=agg(bad),
            loss_kept=agg(keep),loss_same_source_mix=rewt,mm_all=meta['by_source']['megamath-web-pro']['val_loss'],mm_kept=agg(mm),
            drop_valid_tokens=sum(int(t['valid_tokens'])for t in bad)))
        if name=='near':
            print(w,' '.join(f'{x:.6f}'for x in (whole,agg(bad),agg(keep),rewt,agg(mm))))
write('loss_check.csv',loss)
if (P/'independent.json').stat().st_size:
    checks=json.loads((P/'independent.json').read_text())['data']
    assert {key(r) for r in checks}==set(by)
    for c in checks:
        q=by[key(c)]
        for t,k in [('exact','span_1024_100'),('near','span_1024_90'),('exact_copies','copy_1024_100'),('near_copies','copy_1024_90')]:
            assert c[t]==q[k]
        if c['exact']:assert c['lag']==q['longest_d_100']
    print('All 256 row counts and exact periods independently confirmed')
