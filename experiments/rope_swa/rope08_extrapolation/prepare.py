"""Generate two unchanged official RULER v1 tasks with the course tokenizer."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import runpy
import yaml

ROOT=Path(__file__).resolve().parent
LENGTHS=(2048,4096,8192,16384,32768,65536)
TASKS=("niah_single_1","niah_multikey_2")
TOKENIZER="/cfs/tokenizers/course-qwen-tokenizer"
BASELINE="/home/15Cu2Plus/assignment-3/runs/2026-11-28_09:28:17/model.pt"
ALIBI="/home/15Cu2Plus/llm_project_rope_swa/experiments/rope_swa/rope08_fixed_alibi/runs/fixed_alibi/s42/193908/final.pt"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--ruler",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    args.ruler=args.ruler.resolve()
    args.output=args.output.resolve()
    expected="db43f92ff634bbce1c33d1fb15858aec4bba509a"
    revision=args.ruler/"PINNED_REVISION"
    actual=(revision.read_text().strip() if revision.exists() else
            subprocess.check_output(["git","-C",str(args.ruler),"rev-parse","HEAD"],text=True).strip())
    if revision.exists():
        subprocess.run(["sha256sum","-c","SOURCE_SHA256"],cwd=args.ruler,check=True)
    if actual!=expected:raise ValueError("Official RULER revision differs")
    args.output.mkdir(parents=True,exist_ok=True)
    plan=dict(ruler_commit=actual,baseline=BASELINE,alibi=ALIBI,
              baseline_job=36618,alibi_job=193908,lengths=LENGTHS,tasks=TASKS,samples=32,
              generation="greedy, 128 tokens, base template with official answer prefix",
              tokenizer=TOKENIZER,rope_scaling="none",window=512,metrics="official string_match_all",
              nature="RULERv1 two-task pilot, not a full 13-task benchmark",
              natural="complete held-out docs only, same final 512 target tokens across lengths")
    (args.output/"plan.json").write_text(json.dumps(plan,indent=2))
    templates=runpy.run_path(str(args.ruler/"scripts/data/synthetic/constants.py"))["TASKS"]["niah"]
    tasks=yaml.safe_load((args.ruler/"scripts/synthetic.yaml").read_text())
    for length in LENGTHS:
        for task in TASKS:
            additional=[item for k,v in tasks[task]["args"].items() for item in ("--"+k,str(v))]
            subprocess.run([sys.executable,"-B",str(args.ruler/"scripts/data/synthetic/niah.py"),
                "--save_dir",str(args.output/"data"/str(length)),
                "--save_name",task,"--tokenizer_path",TOKENIZER,"--tokenizer_type","hf",
                "--max_seq_length",str(length),"--num_samples","32","--random_seed","42",
                "--tokens_to_generate","128","--template",templates["template"]+templates["answer_prefix"],
                *additional],check=True,cwd=args.ruler/"scripts")


if __name__=="__main__":main()
