"""Keep all 65 prefix snapshots on the node in a temporary private RAM directory."""
from grid import HERE,EARLY,SEEDS
from pathlib import Path
import hashlib,sys,os,subprocess,tempfile,shutil
seed=int(os.environ['SLURM_ARRAY_TASK_ID'])
jobid=os.environ['SLURM_JOB_ID']
assert seed in SEEDS and int(os.environ['SLURM_GPUS_ON_NODE'])==4
src=Path.home()/'projects/assignment-3/trajectory-01b-oeOuUUtx/src'
script=src/'train_01b_optimized.py'
assert hashlib.sha256(script.read_bytes()).hexdigest()=='72da7c35ce50d7af701df084d394c28245f5b45b8fbe28a94943800f89146590'
text=script.read_text()
needle='            save_checkpoint(sharded, args, opts, recipe, name, step)\n'
assert text.count(needle)==1
extra=('        if step == 400:\n'
       '            if rank == 0:\n'
       '                swanlab.finish()\n'
       '            dist.barrier()\n'
       '            return\n')
run=HERE/f'seed{seed}-{jobid}'
run.mkdir(mode=0o700)
path=run/'train_prefix.py'
path.write_text(text.replace(needle,needle+extra))
with (run/'sources.sha256').open('w') as f:
    for file in [*sorted(src.glob('*.py')),path]:
        f.write(hashlib.sha256(file.read_bytes()).hexdigest()+'  '+file.name+chr(10))
env=os.environ.copy()
env['PYTHONPATH']=str(src)+os.pathsep+env.get('PYTHONPATH','')
base=['srun','torchrun','--standalone','--nproc-per-node=4']
ram=Path('/dev/shm')
assert shutil.disk_usage(ram).free>35*(1<<30)
with tempfile.TemporaryDirectory(dir=ram,prefix=f'swa-{jobid}-') as work:
    cmd=base+[str(path),'--rope','partial','--seed',str(seed),'--steps','3815',
              '--output-dir',work,'--checkpoint-steps',*map(str,EARLY[1:])]
    subprocess.run(cmd,cwd=run,env=env,check=True)
    assert len(list(Path(work).glob('*.pt')))==len(EARLY)
    subprocess.run(base+[str(HERE/'gpu_probe.py'),str(seed),work],cwd=HERE,check=True)
    assert len(list((HERE/'stats'/'prefix'/str(seed)).glob('????.npz')))==len(EARLY)
print('Complete',seed,jobid,flush=True)
