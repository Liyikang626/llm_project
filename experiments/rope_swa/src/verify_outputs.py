"""Local integrity checks for the delivered CSV archive, NPZ files, reader and six PNGs."""
from pathlib import Path
import base64,csv,json,zipfile,io
import numpy as np
from PIL import Image
from export import MODELS,values
def read(path):
    with open(path,encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
data=Path('data')
summ=read(data/'summary.csv')
source=read(data/'by_source.csv')
pairs=read(data/'pairs.csv')
rows=read(data/'validation_rows.csv')
mdata=json.loads((data/'metadata.json').read_text())
assert len(summ)==6912 and len(source)==3*len(summ)
assert len(rows)==mdata['rows'] and len(pairs)==mdata['fixed_pairs']
assert sum(int(r['n_segments']) for r in rows)==mdata['segments']
counts=[sum(int(r['global_pairs' if l==3 else 'local_pairs']) for r in rows) for l in range(6)]
assert mdata['visible_pairs_per_head']==counts
for l in range(1,7):
    with Image.open(f'figures/layer_{l}.png') as im:
        assert im.size==(4610,7898) and im.format=='PNG'
        im.verify()
with np.load(data/'fixed.npz',allow_pickle=False) as f:
    fixed=dict(f)
assert fixed['pair_id'].tolist()==[p['pair_id'] for p in pairs]
markup=Path('index.html').read_text()
payload=json.loads(markup.split('id="measurements">',1)[1].split('</script>',1)[0])
assert payload['pairs']==pairs and payload['counts']==counts
assert len(payload['fixed'])==8
for name,encoded in payload['fixed'].items():
    np.testing.assert_array_equal(np.frombuffer(base64.b64decode(encoded),dtype='<f8'),fixed[name].ravel())
for r in pairs:
    assert int(r['m'])-int(r['n'])==int(r['distance'])==int(r['m_in_segment'])-int(r['n_in_segment'])
    assert 0<=int(r['distance'])<=512
num=0
with zipfile.ZipFile(data/'tables.zip') as z:
    assert z.testzip() is None
    def parse(name):
        return csv.reader(io.StringIO(z.read(name).decode('utf-8-sig'),newline=''))
    for m,F in MODELS.items():
        t=fixed[m+'_theta']
        np.testing.assert_allclose(t,100000.**(-np.arange(F)/F),rtol=1e-14)
        assert (fixed[m+'_C']>0).all() and ((fixed[m+'_a']>0)&(fixed[m+'_a']<=np.pi*2/t)).all()
        rs=[r for r in summ if r['model']==m]
        for field in ('C','a','rho'):
            np.testing.assert_array_equal(np.frombuffer(base64.b64decode(payload['summary'][m+'_'+field]),dtype='<f8'),[float(r[field]) for r in rs])
        other=[r for r in source if r['model']==m]
        def array(recs,field):
            return np.array([float(r[field]) for r in recs]).reshape(-1,6,12,F)
        weights=array(other,'n_pairs')
        np.testing.assert_array_equal(weights.sum(0),array(rs,'n_pairs')[0])
        for field in ['A','B','mean_C']+(['rest'] if F==16 else []):
            np.testing.assert_allclose((weights*array(other,field)).sum(0)/weights.sum(0),array(rs,field)[0],atol=1e-11,rtol=1e-12)
        C,a=values(array(rs,'A'),array(rs,'B'),t)
        np.testing.assert_allclose(C,array(rs,'C'),atol=1e-12)
        np.testing.assert_allclose(a,array(rs,'a'),atol=1e-10,rtol=1e-12)
        np.testing.assert_allclose(C/array(rs,'mean_C'),array(rs,'rho'),atol=1e-12)
        for l,h in np.ndindex(6,12):
            table=parse(f'summary/{m}/L{l+1}/H{h:02d}.csv')
            assert next(table)==['i','theta_i','C_i','a_i']
            start=(l*12+h)*F
            assert list(table)==[[r[k] for k in ['i','theta','C','a']] for r in rs[start:start+F]]
        for p,pair in enumerate(pairs):
            pid=pair['pair_id']
            table=parse(f'fixed/{pid}/{m}.csv')
            assert next(table)[:4]==['i','theta_i','C_i','a_i']
            ix=-1
            for ix,r in enumerate(table):
                l,h,i=ix//(F*12),(ix//F)%12,ix%F
                assert int(r[0])==i and float(r[1])==t[i] and float(r[2])==fixed[m+'_C'][p,l,h,i] and float(r[3])==fixed[m+'_a'][p,l,h,i]
                assert (int(r[4]),int(r[5]),int(r[6]),r[7])==(l+1,h,h//3,pid)
                assert (float(r[8])==fixed[m+'_rest'][p,l,h] if F==16 else r[8]=='NA')
            assert ix+1==6*12*F
            num+=ix+1
print('OK:',num,'fixed records,',len(summ),'aggregate records,',len(source),'source records, 6 PNGs and offline viewer')
