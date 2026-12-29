from pathlib import Path
HERE=Path(__file__).resolve().parent
SEEDS=[42,43,44,45]
JOBS={42:47172,43:49393,44:49414,45:49388}
ANCHORS=[0,1,5,10,25,50,100,200,300,382,400]
EARLY=sorted(set(range(0,51,2))|set(range(60,401,10))|set(ANCHORS))
HIST=ANCHORS+[600,*range(800,3601,400),3815]
assert len(EARLY)==65 and len(HIST)==21
def original(seed,s):
    base=Path.home()/'checkpoints/assignment-3/rope_01b'
    folder=base/'trajectory-47172' if seed==42 else base/'seed-sweep-49388'/str(seed)
    suffix=f'_step{s:06d}' if s!=3815 else ''
    return folder/f'rope_0.1b_partial_seed{seed}_3815steps_{JOBS[seed]}{suffix}.pt'
def prefix(seed,s):
    (f,)=(HERE/f'prefix_{seed}').glob(f'weights-*/rope_0.1b_partial_seed{seed}_3815steps_*_step{s:06d}.pt')
    return f
