"""Paired inference only. Save every answer and natural-text per-token loss."""
import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import os
import subprocess

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from inference import load,forward,reset,generate
from prepare import LENGTHS,TASKS


def records(path):
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def natural_cases():
    root=Path("/cfs/datasets/course-llm-pretrain")
    for source in ("climbmix","megamath-web-pro","swallowcode-v2"):
        manifest=json.loads((root/source/"val/manifest.json").read_text())
        for f in manifest["files"]:
            offsets=np.load(root/f["offsets"],mmap_mode="r")
            stream=np.memmap(root/f["path"],dtype="<u2",mode="r")
            eligible=np.flatnonzero(np.diff(offsets)>=16384+513)
            # At most eight documents/source. 32K is one document in this validation set.
            order=sorted(eligible,key=lambda i:(-int(offsets[i+1]-offsets[i]),int(i)))[:8]
            for i in order:
                a,b=int(offsets[i]),int(offsets[i+1])-1
                # Same target positions, progressively add context to their left.
                for length in (4096,8192,16384,32768):
                    if b-a<length+1:continue
                    ids=np.asarray(stream[b-length-1:b],dtype=np.int64)
                    assert not np.any(ids==32770)
                    yield dict(source=source,document=int(i),length=length,
                               targets_start=b-512,targets_end=b,tokens=ids)


def append(path,value):
    with path.open("a") as stream:stream.write(json.dumps(value,allow_nan=False)+"\n")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--ruler",type=Path,required=True)
    args=parser.parse_args()
    out=args.output
    spec=importlib.util.spec_from_file_location("ruler_metrics",args.ruler/"scripts/eval/synthetic/constants.py")
    metric=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metric)
    tok=Tokenizer.from_file("/cfs/tokenizers/course-qwen-tokenizer/tokenizer.json")
    import swanlab
    plan=json.loads((out/"plan.json").read_text())
    plan.update(git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                kernel_commit="b66884e2df012a313e36177118a711ef8e339dc4",
                job=os.environ.get("SLURM_JOB_ID"),gpu=torch.cuda.get_device_name(),
                baseline_seed=1234,alibi_seed=42,precision="BF16 inference, FP32 cross entropy",
                launch_script=str(Path(__file__).parent/"run.sbatch"),command=os.environ.get("LAUNCH_COMMAND"))
    run=swanlab.init(workspace="liyikang24",project="llm_from_scratch",
        name="rope08-extrapolation-36618-vs-193908-"+str(plan["job"]),
        config=plan,mode="online",on_online_error="offline",log_dir=str(out/"swanlog"))
    (out/"swanlab.json").write_text(json.dumps(dict(url=str(getattr(run,"url",None)))))
    torch.set_float32_matmul_precision("highest")
    kinds=("baseline36618","alibi193908")
    models={kind:load(kind) for kind in kinds}
    # Finish natural-text checks early, then alternate checkpoints on every RULER prompt.
    # A timeout therefore retains paired answers rather than just one entire model.
    for kind,model in models.items():
        nat=out/(kind+"-natural.jsonl")
        done={(r["source"],r["document"],r["length"]) for r in records(nat)}
        for case in natural_cases():
            key=(case["source"],case["document"],case["length"])
            if key in done:continue
            ids=case.pop("tokens")
            reset(model)
            logits=forward(model,ids[:-1],tail=512)[0].float()
            loss=F.cross_entropy(logits,torch.tensor(ids[-512:],device="cuda"),reduction="none")
            append(nat,dict(**case,nll=loss.tolist(),mean_nll=float(loss.mean())))
            reset(model)
    done={kind:{(r["length"],r["task"],r["index"]) for r in records(out/(kind+"-ruler.jsonl"))} for kind in kinds}
    for length in LENGTHS:
        for task in TASKS:
            data=records(out/"data"/str(length)/task/"validation.jsonl")
            assert len(data)==32
            for row in data:
                key=(length,task,row["index"])
                text=row["input"]+row["answer_prefix"]
                ids=tok.encode(text,add_special_tokens=False).ids
                assert len(ids)+128<=length
                for kind,model in models.items():
                    if key in done[kind]:continue
                    start=time.monotonic()
                    output=generate(model,ids,128)
                    answer=tok.decode(output)
                    append(out/(kind+"-ruler.jsonl"),dict(kind=kind,length=length,task=task,index=row["index"],
                        input_tokens=len(ids),prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                        predicted=answer,reference=row["outputs"],
                        score=metric.string_match_all([answer],[row["outputs"]]),
                        depth=row["token_position_answer"]/len(ids),
                        seconds=time.monotonic()-start))
            report={}
            for kind in kinds:
                vals=records(out/(kind+"-ruler.jsonl"))
                report[kind]={}
                for n in LENGTHS:
                    for t in TASKS:
                        subset=[x for x in vals if x["length"]==n and x["task"]==t]
                        if subset:
                            report[kind][f"{t}/{n}"]=dict(n=len(subset),score=metric.string_match_all(
                                [x["predicted"] for x in subset],[x["reference"] for x in subset]))
            (out/"summary.json").write_text(json.dumps(report,indent=2))
            swanlab.log({kind+"/"+task+"/score":report[kind][f"{task}/{length}"]["score"]
                         for kind in kinds},step=length)
            print(json.dumps(report),flush=True)
    swanlab.finish()


if __name__=="__main__":main()
