from pathlib import Path

def build_source_index(train_dir, seq_len):
    paths = sorted(Path(train_dir).glob("part-*.bin")) # paths[0] 指向 .../climbmix/train/part-00000.bin
    ends = []
    total = 0

    for path in paths:
        num_tokens = path.stat().st_size // 2  # 每个 token 占 2 字节
        total += max(0, (num_tokens - 1) // seq_len)
        ends.append(total)

    return paths, ends # ends是各个文件的累计切片数

from bisect import bisect_right
import numpy as np

def draw_slice(paths, ends, q, seq_len):
    shard_idx = bisect_right(ends, q) # bisect_right(ends, q) 找第一个累计数大于 q 的文件
    previous_end = ends[shard_idx - 1] if shard_idx > 0 else 0
    local_idx = q - previous_end
    start = local_idx * seq_len

    tokens = np.memmap(paths[shard_idx], dtype="<u2", mode="r")
    return tokens[start : start + seq_len + 1]

import torch

def construct_inputs_and_targets(slices, eod_token_id=32770):
    z = torch.as_tensor(np.stack(slices), dtype=torch.long)  # [2, L+1]
    input_ids = z[:, :-1]                                    # [2, L]
    targets = z[:, 1:].masked_fill(input_ids == eod_token_id, -100)

    is_end = input_ids.eq(eod_token_id)
    is_end[:, -1] = True
    ends = is_end.flatten().nonzero().flatten() + 1
    cu_seqlens = torch.cat([ends.new_zeros(1), ends]).to(torch.int32)

    model_inputs = {
        "input_ids": input_ids,
        "cu_seqlens": cu_seqlens,
        "max_seqlen": int(cu_seqlens.diff().max()),
    }
    return model_inputs, targets

import random

def iter_train_microbatches(root, seq_len, num_steps, rank, world_size, seed=42, *, start_round=0):
    if not 0 <= start_round <= num_steps:
        raise ValueError(start_round)
    rng = random.Random(seed)
    sources = {}

    # 为每个来源准备本次训练要使用的切片编号。每个来源内部无放回。
    for name, per_rank in [("climbmix", 2),
                           ("megamath-web-pro", 1),
                           ("swallowcode-v2", 1)]:
        paths, ends = build_source_index(Path(root) / name / "train", seq_len)
        count = num_steps * world_size * per_rank

        if not ends or ends[-1] < count:
            raise ValueError(f"{name} 的合法切片数不足，需要 {count} 条")

        order = rng.sample(range(ends[-1]), count)
        local_ids = iter(order[rank + start_round * per_rank * world_size::world_size])
        sources[name] = paths, ends, local_ids

    # 每个训练步，当前进程交出两个 microbatch，0.8B 每次更新消费两轮
    for step in range(start_round, num_steps):
        for other in ("megamath-web-pro", "swallowcode-v2"):
            slices = []

            for name in ("climbmix", other):
                paths, ends, ids = sources[name]
                q = next(ids)                              # 取该来源下一个未用编号
                sample = draw_slice(paths, ends, q, seq_len)
                slices.append(sample)

            yield construct_inputs_and_targets(slices)     # 两条切片 → 一小批


