"""Train a 0.1B position-encoding variant with the Task 3 recipe."""

import os

import torch
import torch.distributed as dist

from cross_entropy_optimized import cross_entropy_sum
from data import iter_train_microbatches
from model_01b_optimized import CHECKPOINT_FORMAT, ROPE_DIMS, Transformer, model_args_01b
from model_08b_optimized import USE_DEEP_GEMM, USE_FUSED_GATE_EPILOGUE
from optim import get_lr_linear_decay
from optim_optimized import GroupedAdamW, Muon
from sharded_optim_optimized import ShardedMasterParams
from val_data import validate


SEQ_LEN = 16_384
GLOBAL_BATCH = 32
MICROBATCH = 2
DATA_SEED = 42
PEAK_LR = 1e-2
MIN_LR = 3e-5


def configure_optimizers(model, head_dim, device):
    # 和原版 0.1B 完全相同的四组参数；FP32 主权重和优化器状态按 rank 分片。
    head_matrices, whole_matrices = [], []
    no_decay = [model.embed.weight, model.norm.weight]
    for block in model.layers:
        attn, mlp = block.attn, block.mlp
        head_matrices.extend((attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight))
        whole_matrices.extend((attn.o_proj.weight, attn.g_proj.weight,
                               mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight))
        no_decay.extend((attn.q_norm.weight, attn.k_norm.weight,
                         block.attn_norm.weight, block.mlp_norm.weight))
    head_dims = dict.fromkeys(head_matrices, head_dim)
    head_dims.update(dict.fromkeys(whole_matrices, None))
    # Only the learned variant registers a Parameter here. The fixed variant
    # exposes the same four values as a non-trainable buffer.
    power = model.kerple_powers
    replicated = [power] if isinstance(power, torch.nn.Parameter) else []
    sharded = ShardedMasterParams(model, muon_head_dims=head_dims, replicated_fp32=replicated)
    if USE_FUSED_GATE_EPILOGUE and device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0):
        sharded.enable_direct_wgrad(block.attn.o_proj for block in model.layers)
    muon = Muon([
        {"params": sharded.local_main_weights(head_matrices), "head_dim": head_dim},
        {"params": sharded.local_main_weights(whole_matrices)},
    ], lr=PEAK_LR, momentum=0.95, weight_decay=0.1, variant="moonlight-pe8",
       group_parameters=True, bf16_pe8=True)
    adamw = GroupedAdamW([
        {"params": sharded.local_main_weights(no_decay) + replicated, "weight_decay": 0.0},
        {"params": sharded.local_main_weights([model.lm_head.weight]), "weight_decay": 0.1},
    ], lr=PEAK_LR, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    return sharded, (muon, adamw)


def save_checkpoint(sharded, args, opts, recipe, name, step):
    # All ranks must participate in gathering the FP32 master weights.
    weights = sharded.model_state_dict()
    if dist.get_rank() != 0:
        return
    weights["lm_head.weight"] = weights["lm_head.weight"][:args.vocab_size]
    # Clone each view to omit the backing shards and the padded vocabulary rows.
    compact = {key: value.clone() for key, value in weights.items()}
    payload = {"format": CHECKPOINT_FORMAT, "model": compact,
               "rope_mode": opts.rope, "training": recipe}
    if opts.checkpoint_every or opts.checkpoint_steps:
        payload["step"] = step
    opts.output_dir.mkdir(parents=True, exist_ok=True)
    job_id = os.environ.get("SLURM_JOB_ID") or str(os.getpid())
    suffix = "" if step == opts.steps else f"_step{step:06d}"
    path = opts.output_dir / f"{name}_{job_id}{suffix}.pt"
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    if step == opts.steps:
        print(f"最终 checkpoint 已保存到 {path}", flush=True)
    else:
        print(f"[checkpoint] step={step} path={path}", flush=True)
