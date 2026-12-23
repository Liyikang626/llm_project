"""Stream rank-0 scalar logs from shared storage, independently of the GPU job."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

from schedules import CONFIG

ROOT = Path(__file__).resolve().parent
REPO = "https://github.com/Liyikang626/llm_project"
PROJECT = "liyikang24/llm_from_scratch"
GROUP = "slope-lr-01b-s42"
NAMES = dict(A="linear", B="wsd", C="absolute", D="relative", E="fixed")
MANIFEST = "fccf392a37fb8b6108460f50e15282d10b3e3076c75d2825d3748e802ee07913"
VAL = "ca140789a46d09dfd1b19c10884228cf06f5eb28fa2b888fc9d657e5e544236a"
TOKENIZER = "9113f540313f00317aa6e860d01ea73fbac8b0b3af0f5cbf0c93af047cdf6b4c"


def read(path):
    return json.loads(path.read_text())


def command(arm, dependency=None):
    parts = ["sbatch", "--parsable"]
    if arm == "E":
        if not dependency or not dependency.isdigit():
            raise ValueError("E requires the C job id")
        parts.append("--dependency=afterok:" + dependency)
    return parts + ["run.sh", arm]


def label(arm, sha):
    return f"{GROUP}-{arm}-{NAMES[arm]}-{sha[:8]}"


def metadata(arm, sha, cmd):
    source = f"{REPO}/blob/{sha}/experiments/"
    return dict(
        CONFIG, arm=arm, schedule=CONFIG[arm], commit=sha, submit_command=" ".join(cmd),
        trainer=source + "slope_lr/train.py", launcher=source + "slope_lr/run.sh",
        lr_config=source + "slope_lr/schedules.py", model=source + "training_01b/src/model_01b_optimized.py",
        optimizer_source=source + "training_01b/src/train_01b_optimized.py",
        seed=42, data_seed=42, initial="shared step-zero FP32 checkpoint, BF16 initialization",
        initial_sha256=read(ROOT.parent / "training_01b/fingerprints.json")["initial"]["42"],
        dataset="course-llm-pretrain / CB-v2-SwallowCode-v2-holdout", manifest=MANIFEST,
        train_split="train", val_split="val (held-out, 256 sequences)", val_manifest=VAL,
        mix="ClimbMix, MegaMath-Web-Pro, SwallowCode-V2 2:1:1 by sequences",
        tokenizer="course-qwen-tokenizer", tokenizer_sha256=TOKENIZER, vocab_size=32801,
        eod_id=32770, parameters=104657664, layers=6, width=768, intermediate=2048,
        attention="gated GQA, Q/KV 12/4, dim 128, 5 local window 512 + layer 4 global",
        rope="partial 32/128, base 100000", seq_len=16384, global_batch=32,
        microbatch=2, grad_accum=4, input_token_budget=3815*32*16384,
        precision="BF16 computation, FP32 master weights and moments", gpu="4 x H100",
        optimizer="Muon moonlight-pe8 on 48 matrices, AdamW on embedding, head, norms",
        muon_momentum=0.95, adamw_betas=[0.9, 0.95], eps=1e-8, clip=1.0,
        weight_decay="0.1 on internal matrices and output head, 0 elsewhere",
        launch="srun torchrun --standalone --nproc_per_node=4 train.py --arm " + arm
               + ' --initial "$INITIAL" --data-root "$DATA_ROOT" --output-dir runs/' + arm
               + (' --target "$target"' if arm == "E" else ""),
    )


def slurm(job):
    try:
        result = subprocess.check_output(
            ["sacct", "-Xnj", job, "-o", "State", "-P"], text=True, timeout=20
        ).strip()
        return result.split()[0].rstrip("+") if result else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def stream(run, arm, folder, job, last, sdk):
    out = ROOT / "runs" / arm
    path = out / "metrics.jsonl"
    offset = 0
    checked, state = 0, ""
    current = {}
    while True:
        if path.exists():
            with path.open("rb") as f:
                f.seek(offset)
                for line in f:
                    if not line.endswith(b"\n"):
                        break
                    offset += len(line)
                    row = json.loads(line)
                    t = row.pop("step")
                    current = row
                    if t > last:
                        if t != last + 1:
                            raise ValueError(f"Missing metric after {last}")
                        run.log(row, step=t)
                        last = t
            if last >= 0:
                (folder / "step").write_text(str(last))
        if (out / "complete.json").exists() and last == CONFIG["steps"]:
            final = read(out / "complete.json")
            assert final["job"] == job and final["full_data_verified"]
            assert final["arm"] == arm and final["steps"] == last
            sdk.config.update({**{"result_" + k: v for k, v in final.items()}, "exit_state":"finished"})
            return "success"
        if time.monotonic() - checked >= 90:
            state = slurm(job)
            checked = time.monotonic()
            if state in {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL",
                         "BOOT_FAIL", "DEADLINE", "PREEMPTED", "REVOKED", "COMPLETED"}:
                if state == "COMPLETED" and (out / "complete.json").exists():
                    continue
                if state == "COMPLETED":
                    state = "missing_completion_record"
                sdk.config.update({"exit_state": state, "last_step": last,
                                   "tokens_at_exit": current.get("train/total_input_tokens", 0)})
                return "aborted" if state == "CANCELLED" else "crashed"
        time.sleep(8 if path.exists() else 20)


def main():
    import swanlab as sdk
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=list(NAMES))
    parser.add_argument("--resume-step", type=int)
    args = parser.parse_args()
    arm = args.arm
    os.umask(0o077)
    folder = ROOT / "tracking" / arm
    os.chdir(folder)
    lock = open("tracker.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if Path("finished").exists():
        raise RuntimeError("Already finished")
    spec = read(Path("spec.json"))
    sha = spec["commit"]
    assert re.fullmatch(r"[a-f0-9]{40}", sha)
    workspace, project = PROJECT.split("/")
    name = label(arm, spec.get("registration_commit", sha))
    rid = hashlib.sha256(name.encode()).hexdigest()[:16]
    settings = sdk.Settings(interactive=False, terminal={"proxy_type": "none"},
                            probe={k: False for k in ("hardware", "runtime", "requirements",
                                   "conda", "git", "swanlab", "monitor")})
    run = sdk.init(project=project, workspace=workspace, name=name, group=GROUP,
                   id=rid, resume="allow", tags=["0.1B", "Muon-AdamW", arm], job_type="training",
                   mode="online", settings=settings, config=metadata(arm, sha, spec["cmd"]),
                   description="0.1B 训练学习率对照。按训练步数对齐，排队时间计入页面时长。")
    base = f"https://swanlab.cn/@{PROJECT}/runs/{rid}"
    if run.url.rstrip("/") not in (base, base + "/chart"):
        raise ValueError("Unexpected project or run id")
    sdk.config.update({"execution_commit":sha, "execution_source":f"{REPO}/tree/{sha}/experiments/slope_lr"})
    Path("url").write_text(base + "/chart")
    # The submitter records the job ID after this tracker has registered its run.
    for _ in range(180):
        if Path("job").exists():
            break
        time.sleep(1)
    job = Path("job").read_text().strip()
    if not job.isdigit():
        raise ValueError("Invalid job ID")
    fields = {"slurm_job_id":job}
    if arm == "E":
        fields["dependency_C"] = (folder.parent / "C/job").read_text().strip()
    sdk.config.update(fields)
    last = -1 if args.resume_step is None else args.resume_step
    result = stream(run, arm, folder, job, last, sdk)
    sdk.finish(state=result)
    Path("finished").write_text(result)


if __name__ == "__main__":
    main()
