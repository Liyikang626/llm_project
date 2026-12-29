"""Finish only Slurm array 187445. No training is launched or resubmitted here."""
from pathlib import Path
import hashlib, io, json, os, re, shutil, subprocess, sys, tarfile, time
from datetime import datetime, timedelta
from PIL import Image

ROOT = Path(__file__).resolve().parent
JOB = '187445'
REMOTE = '~/projects/assignment-3/partial_scale_01a2b6a6.wTl50RKH'
SSH = ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12','-o','StrictHostKeyChecking=yes','llm-head']
EXPECTED = re.compile(r'(scale-187445_[012]\.log|metrics/(p64|p32|p16|partial47172|baseline)\.(json|csv)|runs/(p64|p32|p16)/[0-9]+/(recipe\.json|train\.jsonl))')
def log(*args):
    print(datetime.now().isoformat(timespec='seconds'),*args,flush=True)
def remote(cmd):
    return subprocess.run(SSH+['set -e; cd '+REMOTE+'; '+cmd],capture_output=True,timeout=120,check=True).stdout

def collect():
    names='scale-187445_?.log metrics/*.csv metrics/*.json runs/*/*/recipe.json runs/*/*/train.jsonl'
    payload=remote('tar -cf - '+names)
    files={}
    with tarfile.open(mode='r:',fileobj=io.BytesIO(payload)) as archive:
        for entry in archive:
            if not entry.isfile() or not EXPECTED.fullmatch(entry.name) or entry.name in files or entry.size>32000000:
                raise ValueError(entry.name)
            files[entry.name]=archive.extractfile(entry).read()
    if len(files)!=19:
        raise ValueError('Expected 3 job logs, 10 re-evaluation files and 6 training files')
    for name,b in files.items():
        target=ROOT/name
        if not target.resolve().is_relative_to(ROOT) or target.is_symlink():
            raise ValueError(name)
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if target.read_bytes()!=b: raise ValueError('Existing file differs: '+name)
        else:
            with target.open('xb') as f:f.write(b)
    log('Retrieved', len(files), 'artifacts')
def analyze():
    for file in ('results.py','plot.py','report.py'):
        subprocess.run([sys.executable,'-B',file],cwd=ROOT,check=True)
    with Image.open(ROOT/'val_loss.png') as im:
        assert im.size==(3800,2880)
        im.verify()
    links=re.findall(r'\]\(([^)]+)\)',(ROOT/'README.md').read_text())
    assert all((ROOT/f).exists() for f in links)
    html=(ROOT/'all_val_loss.html').read_text()
    values=json.loads(re.search(r'id="dataset">(.*?)</script>',html).group(1))
    assert len(values['values'])==23 and len(values['steps'])==20
    assert all(len(seq)==20 for seq in values['values'].values())
    log('Validated chart, links and interactive data')
def publish(dest):
    files=sorted(p.relative_to(ROOT) for p in ROOT.rglob('*') if p.is_file() and p.name!='SHA256SUMS' and '__pycache__' not in p.parts and not p.name.startswith('.'))
    checksums=''.join(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()+'  '+str(p)+'\n' for p in files)
    (ROOT/'SHA256SUMS').write_text(checksums)
    files.append(Path('SHA256SUMS'))
    for p in files:
        dst=dest/p
        if not dst.resolve().is_relative_to(dest) or dst.is_symlink():raise ValueError(p)
        if dst.exists() and dst.read_bytes()!=(ROOT/p).read_bytes():raise FileExistsError(p)
    for p in files:
        dst=dest/p
        if not dst.exists():
            dst.parent.mkdir(parents=True,exist_ok=True)
            with dst.open('xb') as f:f.write((ROOT/p).read_bytes())
        if dst.read_bytes()!=(ROOT/p).read_bytes():raise IOError(p)
    log('Verified',len(files),'artifacts in',dest)
def main():
    if sys.flags.optimize:raise RuntimeError('Checks require non-optimized Python')
    assert (ROOT/'cluster_path.txt').read_text().strip()==REMOTE
    dest=Path(sys.argv[1]).resolve()
    assert dest.name=='partial_scale' and dest.parent.name=='project' and dest.parent.is_dir()
    limit=datetime.now()+timedelta(hours=48)
    status="for m in baseline partial47172 p64 p32 p16; do if [ -s metrics/$m.json ]; then echo done-$m; fi; done; squeue -rh -u \"$USER\" -o '%i %T' | grep '^187445_' || true"
    misses=0
    while datetime.now()<limit:
        try:
            st=remote(status).decode().splitlines()
            log('Array 187445',st)
            if len([line for line in st if line.startswith('done-')])==5 and not any(line.startswith('187445_') for line in st):
                collect()
                analyze()
                publish(dest)
                return
            misses=0 if any(line.startswith('187445_') for line in st) else misses+1
            if misses>=3:raise RuntimeError('Training or evaluation incomplete, inspect Slurm logs')
            delay=120 if misses or any('RUNNING' in x for x in st) else 600
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:
            if e.cmd[0]!='ssh':raise
            log('SSH unavailable, retrying once connected',str(e)[:90])
            delay=600
        time.sleep(delay)
    raise TimeoutError('Array unfinished, check directly')
if __name__=='__main__':main()
