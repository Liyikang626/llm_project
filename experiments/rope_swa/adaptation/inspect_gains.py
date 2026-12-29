"""Summarize the two RMSNorm weights and row RMS per Q/K plane. No raw projections are exported."""
from pathlib import Path
import csv,sys,hashlib
import torch

torch.set_num_threads(1)
root=Path.home()/'checkpoints/assignment-3'
models={'baseline':root/'baseline_0.1b_final.pt',
 'partial47172':root/'rope_01b/trajectory-47172/rope_0.1b_partial_seed42_3815steps_47172.pt',
 'drop78':Path.home()/'projects/assignment-3/drop78_01a2b6a6.pEdMs5lD/runs/drop78/187392/final.pt'}
out=csv.writer(sys.stdout)
out.writerow('model sha256 layer i gq1 gq2 gk1 gk2 Wq_pair_rms Wk_pair_rms'.split())
for name,path in models.items():
    with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    ckpt=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    sd=ckpt.get('model',ckpt)
    for layer in range(6):
        def w(s):return sd[f'layers.{layer}.attn.{s}.weight'].double()
        gq,gk=w('q_norm'),w('k_norm')
        assert gq.shape==gk.shape==(128,)
        q,k=w('q_proj').reshape(12,128,-1),w('k_proj').reshape(4,128,-1)
        for i in range(16):
            ab=[i,i+16]
            rms=lambda v:float(v[:,ab].square().mean().sqrt())
            out.writerow([name,digest,layer+1,i,*gq[ab].tolist(),*gk[ab].tolist(),rms(q),rms(k)])
