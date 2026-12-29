"""Collect the 20 high-resolution charts and verify a complete publication."""
import re,zipfile,io,csv,hashlib
from pathlib import Path
from PIL import Image
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def pack():
    charts=[ROOT/'figures'/f'layer_{i:02d}.png' for i in range(1,21)]
    archive=ROOT/'20层逐头表.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED) as z:
        for p in charts:
            with Image.open(p) as image:
                assert image.width>=6000 and image.height>=6000
                image.verify()
            z.write(p,p.name)
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist())==20
        for p in charts: assert hashlib.sha256(z.read(p.name)).hexdigest()==digest(p)
    with Image.open(ROOT/'figures/overview.png') as image: image.verify()
    with zipfile.ZipFile(DATA/'fixed_csv.zip') as z, np.load(DATA/'fixed.npz') as f:
        assert len(z.namelist())==110
        c,a,j,s=f['C'],f['a'],f['qk'],f['logit']
        for k,pid in enumerate(f['pair_id']):
            text=z.read(pid+'.csv').decode()
            assert len(text.splitlines())==481
            for idx,row in enumerate(csv.DictReader(io.StringIO(text))):
                layer,head=divmod(idx,24)
                assert (row['pair_id'],int(row['layer']),int(row['head']),int(row['kv_head']))==(pid,layer+1,head,head//6)
                assert float(row['C_7'])==c[k,layer,head,7] and float(row['a_7'])==a[k,layer,head,7]
                assert float(row['qk_127'])==j[k,layer,head,127] and float(row['logit'])==s[k,layer,head]
    for link in re.findall(r'\]\(([^()\n]+)\)',(ROOT/'README.md').read_text()):
        if not link.startswith('http'): assert (ROOT/link).is_file(),link
    assert (ROOT/'index.html').is_file()
    files=sorted(p for p in ROOT.rglob('*') if p.is_file() and p.name!='SHA256SUMS' and not p.name.startswith('.') and '__pycache__' not in p.parts and 'raw' not in p.parts)
    with (ROOT/'SHA256SUMS').open('w') as out:
        for p in files:out.write(f'{digest(p)}  {p.relative_to(ROOT)}\n')
    print('Checked 20 layer images, overview, 108 fixed-pair exports, links;',len(files),'files')

if __name__=='__main__':pack()
