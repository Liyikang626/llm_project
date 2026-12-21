from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from data import construct_inputs_and_targets


def iter_val_microbatches(root, seq_len, rank, world_size):
    sources = [
        ("climbmix.bin", 128),
        ("megamath-web-pro.bin", 64),
        ("swallowcode-v2.bin", 64),
    ]

    for filename, num_slices in sources:
        path = Path(root) / "val" / filename
        tokens = np.memmap(path, dtype="<u2", mode="r")

        # 验证文件已经切好了，每一行都是独立的 L+1 个 token。
        rows = tokens.reshape(num_slices, seq_len + 1)

        # 8 卡时，rank 0 取第 0、8、16……行，rank 1 取第 1、9、17……行。
        local_rows = rows[rank::world_size]

        # 每次取两行，复用 data.py 来构造 inputs 和 targets。
        for start in range(0, len(local_rows), 2):
            slices = local_rows[start:start + 2]
            yield construct_inputs_and_targets(slices)


def _cross_entropy_sum(logits, targets):
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                           ignore_index=-100, reduction="sum")


@torch.no_grad()
def validate(ddp_model, root, seq_len, rank, world_size, device, *, loss_sum_fn=_cross_entropy_sum):
    ddp_model.eval()

    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    total_valid = torch.zeros((), dtype=torch.long, device=device)

    for inputs, targets in iter_val_microbatches(root, seq_len, rank, world_size):
        inputs["input_ids"] = inputs["input_ids"].to(device)
        inputs["cu_seqlens"] = inputs["cu_seqlens"].to(device)
        targets = targets.to(device)
        

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            logits = ddp_model(**inputs)
            # 第十三轮优化：0.8B 训练可传入同一个融合损失；其他训练入口沿用 PyTorch。
            loss_sum = loss_sum_fn(logits, targets)

        total_loss += loss_sum
        total_valid += (targets != -100).sum()
        del logits

    # 每张卡都跑完自己的数据后，再汇总这两个数。
    dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_valid, op=dist.ReduceOp.SUM)

    ddp_model.train()
    return total_loss / total_valid
