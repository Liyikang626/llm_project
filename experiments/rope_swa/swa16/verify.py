"""Check a finished SWA16 publication, including the archive contents."""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile
from PIL import Image
from analysis import ROOT, DATA, MODES, METRICS, check, sha, read

def verify():
    for line in (ROOT/'training.sha256').read_text().splitlines():
        h, file = line.split()
        check(h==sha(ROOT/file),file)
    for page in ('README.md','复现说明.md'):
        for link in re.findall(r'\]\(([^()\n]+)\)',(ROOT/page).read_text()):
            check((ROOT/link).exists(),link)
    figs = ROOT/'figures'
    figures = [figs/f'layer_{l}.png' for l in range(1,7)]
    with zipfile.ZipFile(ROOT/'六层对照图.zip') as pack:
        check(pack.namelist()==[p.name for p in figures], 'six main figures')
        for p in figures:
            check(hashlib.sha256(pack.read(p.name)).hexdigest()==sha(p),p.name)
    for p in [*figures,*(figs/'baseline').glob('layer_*.png'),*(figs/'partial').glob('layer_*.png'),
              figs/'val_loss.png',figs/'frequency.png']:
        with Image.open(p) as img:
            check(img.width>=3000 and img.height>=2300, p.name)
            img.verify()
    with zipfile.ZipFile(DATA/'fixed_csv.zip') as z:
        check(len(z.namelist())==110 and z.testzip() is None,'CSV archive')
        for k in range(1,109):
            pid=f'P{k:03d}'
            t = list(csv.DictReader(io.StringIO(z.read(pid+'.csv').decode())))
            check(len(t)==288 and {x['model'] for x in t}==set(MODES),pid)
            for r in t:
                nf=int(r['nfreq'])
                check(r['pair_id']==pid and sum(v!='' for key,v in r.items() if key.startswith('C_'))==nf,pid)
                check(sum(v!='' for key,v in r.items() if key.startswith('qk_'))==128-2*nf,pid)
    for mode in MODES:
        p=METRICS/(mode+'.json')
        check(json.loads(p.read_text())['rows_sha256']==sha(p.with_suffix('.csv')),mode)
    check(len(read(METRICS/'val_loss.csv'))==4 and len(read(METRICS/'curves.csv'))==20,'summary')
    check(len(read(DATA/'frequency_by_layer.csv'))==24 and len(read(DATA/'alibi_distance.csv'))==513,'overview')
    page=(ROOT/'index.html').read_text()
    check('__SWA16_PAYLOAD__' not in page and 'P108' in page and all(m in page for m in MODES),'viewer')
    check('src="http' not in page,'offline page')
    print('OK. Training hashes, local links, all PNGs, six-layer archive, 108 pair exports, metrics, and viewer.')

if __name__=='__main__':
    verify()
