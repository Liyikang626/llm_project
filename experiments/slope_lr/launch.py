"""Launch the five Slurm jobs once from a clean, pinned source tree."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from track import ROOT, MANIFEST, VAL, PROJECT, command, label


def preflight():
    import swanlab
    sha = (ROOT / "commit.txt").read_text().strip()
    if not re.fullmatch(r"[a-f0-9]{40}", sha):
        raise ValueError("Missing commit ID")
    subprocess.run(["sha256sum", "--check", "--quiet", "sources.sha256"], check=True)
    if not Path(os.environ["INITIAL"]).is_file():
        raise FileNotFoundError("INITIAL")
    data = Path(os.environ["DATA_ROOT"])
    for name, digest in [("manifest.json", MANIFEST), ("val/manifest.json", VAL)]:
        if hashlib.sha256((data / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Dataset manifest mismatch")
    api = swanlab.Api()
    if api.project(PROJECT).visibility != "PRIVATE":
        raise ValueError("Unexpected project visibility")
    return sha, {r.name for r in api.runs(PROJECT)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    os.chdir(ROOT)
    sha, existing = preflight()
    job_c = None
    for arm in "CABDE":
        out = ROOT / "tracking" / arm
        if (out / "job").exists():
            job = (out / "job").read_text().strip()
            print(arm, "already submitted", job, flush=True)
            if arm == "C":
                job_c = job
            continue
        if label(arm, sha) in existing or out.exists() or (ROOT / "runs" / arm).exists():
            raise RuntimeError(f"Check existing record for {arm} before continuing")
        cmd = command(arm, job_c if args.submit else "0")
        print(" ".join(cmd), flush=True)
        if not args.submit:
            continue
        out.mkdir(parents=True, exist_ok=False)
        spec = {"commit":sha, "cmd":cmd}
        # Reuse an interrupted pre-submission registration without duplicating a run.
        prior = out.with_name(arm + ".registration")
        if prior.exists():
            if (prior / "job").exists() or (prior / "url").exists():
                raise RuntimeError("Prior registration went past the submission gate")
            old = json.loads((prior / "spec.json").read_text())
            if old["cmd"] != cmd or label(arm, old["commit"]) not in existing:
                raise RuntimeError("Prior registration does not match")
            spec["registration_commit"] = old["commit"]
        (out / "spec.json").write_text(json.dumps(spec))
        with (out / "tracker.log").open("a") as log:
            proc = subprocess.Popen([sys.executable, "-u", "track.py", arm], stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        (out / "pid").write_text(str(proc.pid))
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError(f"Tracker exited before registering {arm}")
            if (out / "url").exists() and (out / "url").stat().st_size:
                break
            time.sleep(1)
        else:
            raise TimeoutError("SwanLab registration timed out")
        job = subprocess.check_output(cmd, text=True).strip().split(";")[0]
        if not job.isdigit():
            raise RuntimeError(f"Unexpected Slurm output for {arm}")
        (out / "job.tmp").write_text(job)
        (out / "job.tmp").replace(out / "job")
        if arm == "C":
            job_c = job
        print(arm, job, (out / "url").read_text(), flush=True)


if __name__ == "__main__":
    main()
