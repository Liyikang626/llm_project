"""Fill the offline viewer with full measured time series, including separate anchor points."""
from pathlib import Path
import argparse,csv,json
from probe_steps import GRID,ANCHORS,HERE

def series(name, key):
    with (HERE/name).open() as f:
        for r in csv.DictReader(f):
            label=key(r)
            if label is None:continue
            yield label,r['run'],int(r['step']),[round(float(r[k]),9) for k in ('nope_share','mean_abs_rope','mean_abs_nope')]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('destination',type=Path)
    opt=ap.parse_args()
    output={}
    for filename,key in [('summary.csv',lambda r:'SWA' if r['group']=='SWA' else None),
                         ('layers.csv',lambda r:r['layer']),
                         ('heads.csv',lambda r:r['layer']+'-'+r['head'])]:
        for label,run,s,nums in series(filename,key):
            k='r' if run=='replay' else 'o'
            z=output.setdefault(label,dict(r={},o={}))
            assert s not in z[k]
            z[k][s]=nums
    assert len(output)==79 and all(sorted(x['r'])==GRID and sorted(x['o'])==ANCHORS for x in output.values())
    source=(HERE/'viewer.template.html').read_text()
    encoded=json.dumps(output,separators=(',',':'),allow_nan=False)
    assert source.count('MEASUREMENTS_JSON')==1 and '<' not in encoded
    page=source.replace('MEASUREMENTS_JSON',encoded)
    assert len(page.encode())<1000000
    opt.destination.write_text(page)
if __name__=='__main__':main()
