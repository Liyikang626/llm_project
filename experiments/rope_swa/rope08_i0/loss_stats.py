"""Pair 2048-token prefix NLLs within validation rows and bootstrap by source."""
from analyze import *
def phase_loss():
    rows=[{r['mode']:r for r in read(f)} for f in sorted((P/'phase_loss').glob('row_*.csv'))]
    assert len(rows)==12 and all(len(x)==7 for x in rows)
    assert len({(e['baseline']['source'],e['baseline']['row']) for e in rows})==12
    sources=('climbmix','megamath-web-pro','swallowcode-v2')
    src=np.array([e['baseline']['source'] for e in rows])
    rng=np.random.default_rng(51)
    B=np.hstack([rng.choice(np.where(src==s)[0],size=(10000,4)) for s in sources])
    val=lambda mode,k:np.array([float(z[mode][k]) for z in rows])
    n=val('baseline','targets')
    assert n.sum()==24558
    assert abs(val('baseline','nll').sum()/n.sum()-float(read('data/loss_summary.csv')[0]['loss']))<1e-6
    out=[]
    for m in rows[0]:
        df=val(m,'delta')
        np.testing.assert_allclose(df,val(m,'nll')-val('baseline','nll'))
        low,hi=np.percentile(df[B].sum(1)/n[B].sum(1),[2.5,97.5])
        out.append(dict(mode=m,targets=int(n.sum()),loss=val(m,'nll').sum()/n.sum(),delta=df.sum()/n.sum(),lo=low,hi=hi,positive=int((df>0).sum()),**{s:df[src==s].sum()/n[src==s].sum() for s in sources}))
    save('phase_loss.csv',out)
if __name__=='__main__':phase_loss()
