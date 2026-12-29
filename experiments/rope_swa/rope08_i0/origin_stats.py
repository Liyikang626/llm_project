"""Collect weighted results of phase perturbations and first-layer interventions."""
from analyze import *
def origin():
    rows=[r for f in sorted((P/'origin').glob('row_*.csv')) for r in read(f)]
    assert len(rows)==72
    tests=[];parts=[]
    for h in range(18,24):
        t=tag(2,h)
        rec=[r for r in rows if r['label']==t]
        assert len(rec)==12 and len({(r['source'],r['row']) for r in rec})==12
        assert all(0<=int(r['row'])<4 for r in rec)
        def avg(k,w):
            return np.average([float(r[k]) for r in rec],weights=[int(r[w]) for r in rec])
        n=sum(int(r['queries']) for r in rec)
        assert n==12873
        for name in ['actual','earlier_peak','later_peak','constant','drop0','embedding_only','skip_mlp','skip_attn']:
            row=dict(label=t,mode=name,n=n)
            for k in 'p0 p1 p2 top0 top1 top2 tv'.split():
                row[k]=avg(name+'_'+k,'queries')
            row['rows_peak0'],row['rows_peak1'],row['rows_peak2']=[sum(int(r[name+'_peak'])==d for r in rec) for d in range(3)]
            tests.append(row)
        for which in ('q','k'):
            def xy(k):return np.array([avg(which+'_'+k+'_'+dim,'tokens') for dim in 'xy'])
            total=xy('full')
            np.testing.assert_allclose(sum(xy(k) for k in ('embedding','attn1','mlp1')),total,atol=1e-5)
            for part in ('embedding','attn1','mlp1','full'):
                x=xy(part)
                parts.append(dict(label=t,which=which,source=part,tokens=sum(int(r['tokens']) for r in rec),x=x[0],y=x[1],norm=np.linalg.norm(x),projection=x@total/(total@total)))
    save('phase_test.csv',tests);save('origin_stats.csv',parts)
    for r in tests:
        if r['label']=='L02Q21':print(r['mode'],*[round(r[k],4) for k in 'p0 p1 p2 top0 top1 top2 tv'.split()],r['rows_peak0'],r['rows_peak1'],r['rows_peak2'])
    for r in parts:
        if r['label']=='L02Q21':print(r['which'],r['source'],*[round(r[k],5) for k in 'x y projection'.split()])
def paired():
    fs=sorted((P/'path').glob('row_*.csv'))
    out=[]
    for h in range(24):
        t=tag(6,h)
        rows=[{r['mode']:r for r in read(f) if r['label']==t} for f in fs]
        val=lambda mode,k:np.array([float(z[mode][k]) for z in rows])
        n=val('d1','n')
        rng=np.random.default_rng(51)
        B=np.hstack([rng.choice([j for j,e in enumerate(rows) if e['d1']['source']==s],size=(10000,4)) for s in ('climbmix','megamath-web-pro','swallowcode-v2')])
        for first,second in [('d1','d2'),('zero20','zero12')]:
            for k in ('after','both','next','after_matched','after_over_matched'):
                def measure(mode):
                    if k=='after_over_matched':return val(mode,'after')-val(mode,'after_matched')
                    return val(mode,k)
                df=measure(first)-measure(second)
                low,hi=np.percentile((df*n)[B].sum(1)/n[B].sum(1),[2.5,97.5])
                out.append(dict(label=t,first=first,second=second,metric=k,delta=np.average(df,weights=n),low=low,high=hi,fell=int((df<0).sum())))
    save('paired.csv',out)
if __name__=='__main__':origin();paired()
