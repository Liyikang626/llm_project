"""Create the user-requested numeric tables separately from the private activation archive."""
import csv,json,shutil,zipfile,io
from pathlib import Path
import numpy as np
from export import writefile,safe,MODELS

def prepare(origin,out):
    out.mkdir(exist_ok=True,parents=True)
    for filename in ('summary.csv','by_source.csv','validation_rows.csv','unrotated.csv'):
        shutil.copyfile(origin/filename,out/filename)
    with (origin/'pairs.csv').open(encoding='utf8',newline='') as f:
        pairs=list(csv.DictReader(f))
    cols='pair_id category source row m n distance q_text k_text q_id k_id m_in_segment n_in_segment'.split()
    writefile(out/'pairs.csv',cols,([p[c] for c in cols] for p in pairs))
    meta=json.loads((origin/'metadata.json').read_text())
    for model,vals in meta['models'].items():
        vals['file']=Path(vals['file']).name
        vals.pop('data',None)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    # Explicit allow-list. Do not copy any internal hidden states, Q/K components,
    # original validation documents, text snippets or per-row moment archives.
    with np.load(origin/'fixed.npz',allow_pickle=False) as raw:
        take=['pair_id']+[m+'_'+k for m in MODELS for k in ['theta','C','a']]+['baseline_rest','partial_rest']
        vals={key:raw[key] for key in take}
    np.savez_compressed(out/'fixed.npz',**vals)

def build_archive(out):
    with (out/'pairs.csv').open(encoding='utf-8',newline='') as f: pairs=list(csv.DictReader(f))
    with (out/'summary.csv').open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    with np.load(out/'fixed.npz',allow_pickle=False) as f:
        data=dict(f)
    assert data['pair_id'].tolist()==[p['pair_id'] for p in pairs]
    with zipfile.ZipFile(out/'tables.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as archive:
        def add(filename,columns,rows):
            buf=io.StringIO(newline='')
            w=csv.writer(buf); w.writerow(columns);w.writerows(rows)
            archive.writestr(filename,buf.getvalue().encode('utf-8-sig'))
        for filename in ['pairs.csv','summary.csv','unrotated.csv','validation_rows.csv','by_source.csv','metadata.json']:
            archive.write(out/filename,filename)
        for m,F in MODELS.items():
            freqrows=[r for r in rows if r['model']==m]
            cols=['i','theta_i','C_i','a_i']
            for l,h in np.ndindex(6,12):
                selected=[r for r in freqrows if int(r['layer'])==l+1 and int(r['head'])==h]
                assert [int(r['i']) for r in selected]==list(range(F))
                add(f'summary/{m}/L{l+1}/H{h:02d}.csv',cols,([r[k] for k in ['i','theta','C','a']] for r in selected))
            th=data[m+'_theta']
            C,a=data[m+'_C'],data[m+'_a']
            for p,probe in enumerate(pairs):
                pid=probe['pair_id']
                add(f'fixed/{pid}/{m}.csv',cols+['layer','head','kv_head','pair_id','rest'],
                    ([i,th[i],C[p,l,h,i],safe(a[p,l,h,i]),l+1,h,h//3,pid,
                      data[m+'_rest'][p,l,h] if F==16 else 'NA']
                     for l,h,i in np.ndindex(6,12,F)))

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--origin',type=Path,help='Internal cluster directory. Leave out to only build the CSV package.')
    ap.add_argument('--out',type=Path,default=Path('data'))
    ap.add_argument('--no-zip',action='store_true')
    args=ap.parse_args()
    if args.origin: prepare(args.origin,args.out)
    if not args.no_zip: build_archive(args.out)
