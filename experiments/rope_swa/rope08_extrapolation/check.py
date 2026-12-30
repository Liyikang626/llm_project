"""Verify cached inference equals a full causal forward, including the 512 boundary."""
import argparse
import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).parent))
from inference import architecture as m,attach,forward,reset,configure_bias


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cuda",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    device="cuda" if args.cuda else "cpu"
    dtype=torch.bfloat16 if args.cuda else torch.float32
    for alibi in (False,True):
        cfg=m.ModelArgs(64,96,128,24,4,128,32,4,100000,param_dtype=dtype)
        original=configure_bias(m.Transformer(cfg).to(device).eval(),alibi)
        candidate=attach(copy.deepcopy(original))
        # 512 boundary is tested by long prefill plus cached tokens.
        n=517 if args.cuda else 21
        ids=torch.randint(0,64,(1,n+3),device=device)
        reset(candidate)
        with torch.inference_mode():
            for i in range(4):
                prefix=ids[:,:n+i]
                if args.cuda:
                    cu=torch.tensor([0,prefix.numel()],dtype=torch.int32,device=device)
                    expected=original(input_ids=prefix,cu_seqlens=cu,max_seqlen=prefix.numel(),last_token_only=True)
                else:
                    expected=original(input_ids=prefix,last_token_only=True)
                if i==0:actual=forward(candidate,prefix[0],tail=1)
                else:actual=forward(candidate,[int(ids[0,n+i-1])],start=n+i-1)
                torch.testing.assert_close(actual.float(),expected.float(),
                    rtol=.025 if args.cuda else 1e-4,atol=.025 if args.cuda else 2e-5)
                assert all(l.attn._cached[0].shape[-2]<=512 for l in candidate.layers[:3])
            reset(candidate)
            first=forward(candidate,ids[0,:n],tail=4)
            assert first.shape==(1,4,64)
        print("PASS",device,"fixed_alibi",alibi,"prefill, cache, absolute positions, tail logits")


if __name__=="__main__":main()
