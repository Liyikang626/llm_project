"""Create the six-layer ZIP and a relative-path SHA-256 inventory."""
from pathlib import Path
import zipfile
from verify import verify
from analysis import ROOT,sha

if __name__=='__main__':
    with zipfile.ZipFile(ROOT/'六层对照图.zip','w',compression=zipfile.ZIP_STORED) as z:
        for l in range(1,7):
            name=f'layer_{l}.png'
            z.write(ROOT/'figures'/name,name)
    verify()
    files = sorted(p for p in ROOT.rglob('*') if p.is_file() and p.name!='SHA256SUMS'
                   and not p.name.startswith('.') and '__pycache__' not in p.parts)
    with (ROOT/'SHA256SUMS').open('w') as out:
        for path in files:
            out.write(f'{sha(path)}  {path.relative_to(ROOT)}\n')
    print('Checksums',len(files),'files')
