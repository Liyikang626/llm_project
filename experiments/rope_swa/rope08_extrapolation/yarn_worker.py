"""One additional checkpoint, exact existing RULER samples, no sample regeneration."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

import torch
from tokenizers import Tokenizer
from inference import load,generate
from prepare import LENGTHS,TASKS
from worker import records,append
from yarn import apply,CONFIG


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--samples",type=Path,required=True)
    p.add_argument("--ruler",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    hashes={}
    for length in LENGTHS:
        for task in TASKS:
            file=args.samples/"data"/str(length)/task/"validation.jsonl"
            assert len(records(file))==32
            hashes[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
    plan=dict(checkpoint="36618",checkpoint_seed=1234,sample_source=str(args.samples),
              sample_sha256=hashes,yarn=CONFIG,tasks=TASKS,lengths=LENGTHS,samples=32,
              generation="same greedy128 and stop IDs as original eval",
              git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              gpu=torch.cuda.get_device_name(),job=os.environ.get("SLURM_JOB_ID"),
              kernel_commit="b66884e2df012a313e36177118a711ef8e339dc4",
              precision="BF16 forward, FP32 RoPE tables and cache attention",
              command=os.environ.get("LAUNCH_COMMAND"))
    (args.output/"plan.json").write_text(json.dumps(plan,indent=2))
    import swanlab
    run=swanlab.init(workspace="liyikang24",project="llm_from_scratch",
                    name="rope08-yarn36618-ruler-"+str(plan["job"]),mode="online",
                    on_online_error="offline",config=plan,log_dir=str(args.output/"swanlog"))
    (args.output/"swanlab.json").write_text(json.dumps(dict(url=str(getattr(run,"url",None)))))
    spec=importlib.util.spec_from_file_location("ruler_metrics",args.ruler/"scripts/eval/synthetic/constants.py")
    metric=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metric)
    tok=Tokenizer.from_file("/cfs/tokenizers/course-qwen-tokenizer/tokenizer.json")
    torch.set_float32_matmul_precision("highest")
    model=apply(load("baseline36618"))
    path=args.output/"yarn36618-ruler.jsonl"
    done={(x["length"],x["task"],x["index"]) for x in records(path)}
    for length in LENGTHS:
        for task in TASKS:
            file=args.samples/"data"/str(length)/task/"validation.jsonl"
            for row in records(file):
                key=(length,task,row["index"])
                if key in done:continue
                text=row["input"]+row["answer_prefix"]
                ids=tok.encode(text,add_special_tokens=False).ids
                assert len(ids)+128<=length
                start=time.monotonic()
                answer=tok.decode(generate(model,ids,128))
                append(path,dict(kind="yarn36618",length=length,task=task,index=row["index"],
                    input_tokens=len(ids),prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    predicted=answer,reference=row["outputs"],
                    score=metric.string_match_all([answer],[row["outputs"]]),
                    depth=row["token_position_answer"]/len(ids),seconds=time.monotonic()-start))
            subset=[x for x in records(path) if x["length"]==length and x["task"]==task]
            score=metric.string_match_all([x["predicted"] for x in subset],[x["reference"] for x in subset])
            swanlab.log({task+"/score":score},step=length)
            print(json.dumps(dict(length=length,task=task,n=len(subset),score=score)),flush=True)
    swanlab.finish()


if __name__=="__main__":main()
