"""Check rank 0 of the actual course loader on CPU. Point --src at your trusted training source."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path("/cfs/datasets/course-llm-pretrain"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if not (args.src / "data.py").is_file():
        parser.error("Expected <src>/data.py")
    sys.path.insert(0, str(args.src.resolve()))
    import data
    import torch
    if Path(data.__file__).resolve() != (args.src / "data.py").resolve():
        raise RuntimeError("Wrong data module")
    torch.set_num_threads(1)
    batches = data.iter_train_microbatches(root=args.root, seq_len=16384, num_steps=2*15260,
                                          rank=0, world_size=8, seed=args.seed)
    result = {"rank": 0, "data_seed": args.seed, "first_4_microbatches": []}
    for _ in range(4):
        x, y = next(batches)
        h = hashlib.sha256()
        for a in (x["input_ids"], y, x["cu_seqlens"], torch.as_tensor(x["max_seqlen"])):
            h.update(str(tuple(a.shape)).encode("ascii"))
            h.update(a.detach().cpu().numpy().astype("<i8", copy=False).tobytes())
        result["first_4_microbatches"].append(h.hexdigest())
    if args.reference:
        other = json.loads(args.reference.read_text(encoding="utf-8"))
        if result != other:
            print("DIFFERENT: first optimizer step of rank 0, or seed.")
            print(json.dumps(result, indent=2))
            return 1
        print("MATCH: rank 0, first four microbatches, inputs/targets/cu_seqlens/max_seqlen.")
    else:
        print(json.dumps(result, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
