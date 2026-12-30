"""CPU-only orchestration: three models x eight independent four-row workers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

import measure as audit

ROOT = Path(__file__).resolve().parent


def setup():
    torch.set_num_threads(12)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")


def worker(output):
    setup()
    rank = int(os.environ["SLURM_PROCID"])
    assert 0 <= rank < 24
    plan = json.loads((output/"plan.json").read_text())
    kind, checkpoint = list(plan["checkpoints"].items())[rank//8]
    shard = rank % 8
    out = output/kind
    xs, meta = audit.team.dataset(audit.team.VAL)
    pairs = audit.team.samples(xs, audit.team.TOKENIZER)
    net = audit.load(kind, checkpoint, torch.device("cpu"))
    if shard == 0:
        with Path(checkpoint).open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        info = dict(kind=kind, checkpoint=checkpoint, checkpoint_sha256=digest,
                    theta=net.rotary_emb.inv_freq.numpy().astype(float).tolist(),
                    mscale=getattr(net.rotary_emb, "mscale", 1.),
                    checkpoint_source_dtypes=net._checkpoint_dtype_counts,
                    qk_precision="CPU FP32, no GPU", accumulation="FP64 exact visible-pair rolling reducer",
                    global_layers=[4,8,12,16,20], swa_max_distance=512,
                    coefficient_definition="C from QK-Norm-before-RoPE; C_effective=mscale^2*C; C_logit=C_effective/sqrt(128)",
                    phase_definition="a=atan2_positive(B,A)/actual_theta; rho=C/E[hypot(A_pair,B_pair)]",
                    validation_sha256={k:meta[k]["sha256"] for k in xs}, commit=plan["commit"])
        (out/"metadata.json").write_text(json.dumps(info, indent=2))
        (out/"pairs.json").write_text(json.dumps([{k:v for k,v in r.items() if not k.endswith("_context")} for r in pairs]))
    for j in range(shard, 32, 8):
        source, row = audit.team.schedule()[j]
        existing = out/f"row_{j:03d}.npz"
        if existing.exists():
            with np.load(existing, allow_pickle=False) as prior:
                assert str(prior["source"]) == source and int(prior["row"]) == row
                assert prior["sums"].shape == (20,24,304) and np.isfinite(prior["sums"]).all()
            print(json.dumps(dict(worker=rank,model=kind,row_order=j,reused=True)),flush=True)
            continue
        chosen = [r for r in pairs if r["source"] == source and r["row"] == row]
        start = time.monotonic()
        arrays = audit.forward(net, xs[source][row], chosen, kind)
        tmp = out/f"row_{j:03d}.tmp.npz"
        np.savez(tmp, **arrays, source=source, row=row,
                 ids=np.array([r["pair_id"] for r in chosen], dtype="U4"))
        tmp.replace(out/f"row_{j:03d}.npz")
        print(json.dumps(dict(worker=rank, model=kind, row_order=j, source=source, row=row,
                              seconds=time.monotonic()-start)), flush=True)
    (out/f"worker_{shard}.done").write_text("complete\n")


def orchestrate(output, resume_from=None):
    setup()
    output.mkdir(parents=True, exist_ok=False)
    plan = json.loads((ROOT/"plan.json").read_text())
    plan.update(device="CPU", gpu_count=0, max_h100_gpu_hours=0,
                nodes=3, workers=24, workers_per_model=8, cpus_per_worker=12,
                time_limit_minutes=24, max_cpu_core_hours=24*12*24/60,
                job_id=os.environ["SLURM_JOB_ID"], replaces_failed_job=194706,
                cancelled_gpu_recovery_job=194713,
                commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    checks = dict(attention=audit.check_attention(torch.device("cpu")), reducer=audit.team.dense_test())
    plan["checks"] = checks
    print("CPU PREFLIGHT PASSED", json.dumps(checks), flush=True)
    (output/"plan.json").write_text(json.dumps(plan, indent=2))
    for kind in plan["checkpoints"]:
        (output/kind).mkdir()
    if resume_from:
        previous = json.loads((resume_from/"plan.json").read_text())
        assert previous["checkpoints"] == plan["checkpoints"]
        reused = {}
        for kind in plan["checkpoints"]:
            reused[kind] = []
            for file in (resume_from/kind).glob("row_*.npz"):
                shutil.copyfile(file, output/kind/file.name)
                reused[kind].append(file.name)
        plan.update(resume_from=str(resume_from),reused_row_files=reused,
                    source_row_commit=previous["commit"])
        (output/"plan.json").write_text(json.dumps(plan,indent=2))
    import swanlab
    run = swanlab.init(workspace="liyikang24", project="llm_from_scratch",
        name="rope08-C-a-rho-cpu-"+os.environ["SLURM_JOB_ID"], mode="online", on_online_error="offline",
        config=plan, log_dir=str(output/"swanlog"))
    (output/"swanlab.json").write_text(json.dumps(dict(url=str(getattr(run,"url",None)))))
    started = time.monotonic()
    try:
        subprocess.run(["srun","--ntasks=24","--cpu-bind=cores","python","-Bu",str(Path(__file__)),
                        "--worker","--output",str(output)], check=True)
        for kind in plan["checkpoints"]:
            out = output/kind
            assert len(list(out.glob("worker_*.done"))) == 8
            info = json.loads((out/"metadata.json").read_text())
            audit.export(out, kind, np.array(info["theta"]), info["mscale"], info)
            swanlab.log({kind+"/completed_rows":32,kind+"/coefficients":7680})
        (output/"completed.json").write_text(json.dumps(dict(status="completed",models=3,seconds=time.monotonic()-started)))
        swanlab.log({"summary/completed":1,"summary/gpu_hours":0,"summary/models":3,
                     "summary/wall_seconds":time.monotonic()-started})
    except BaseException:
        swanlab.log({"summary/completed":0,"summary/failed":1})
        raise
    finally:
        swanlab.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--resume-from",type=Path)
    args=p.parse_args()
    with torch.inference_mode():
        worker(args.output) if args.worker else orchestrate(args.output,args.resume_from)
