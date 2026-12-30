# 0.1B global half-head ALiBi

Two full training arms: fixed versus learned ALiBi on query heads **0–5** of **layer 4 (1-based)**. These are two complete KV groups under 12Q/4KV GQA. Use the selected heads' original **12-head** ALiBi slopes; do not regenerate a 6-head slope table. Both arms keep the original RoPE on every head and layer: `rope_dim=32`, 16 frequency planes in a 128-dimensional head. SWA layers have no additional position bias.

The learned arm starts identically and adds only six FP32 log-slope parameters, `s=s0*exp(eta)`, initialized to zero, trained with the existing AdamW learning rate and zero decay. The other six heads always have exactly zero bias. There is no slope clipping or additional regularizer. Log the learned slopes and their gradient norm.

Training source was copied from `bias_swa/train` at repository commit `b66884e` (included in parent history), with the original optimized 0.1B architecture, dataset sampler and training recipe preserved. The tiled slope-gradient reducer is adapted from `b08_swa/continuation/train/linear_reduce.py`: 12Q/4KV, full attention within each packed document, six selected heads. It bounds each query tile's key traversal by its earliest document start and causal end. GPU preflight compares output and all Q/K/V and slope gradients against eager attention, including a document longer than 512 and ragged boundaries. It must pass before model initialization/training. SWA continues to use FlashAttention 3.

## Recipe and resources

`config.json` is the frozen experiment specification. Each arm uses 4 H100s, 3815 steps, sequence length 16384, global batch 32, microbatch 2, accumulation 4, seed/data seed 42 and 2,000,158,720 input tokens. Muon/AdamW peak LR 0.01, 382-step warmup then linear decay to 0.00003. See runtime `recipe.json` for dataset, optimizer and provenance details. Validation uses the unchanged fixed 256-row course split every 200 steps and at the end.

Slurm array tasks 0/1 run fixed/learned respectively, at most 90 minutes each, total hard resource ceiling **12 H100 GPU-hours**. Runs may execute concurrently. No automatic resubmission. JSONL histories and checkpoints stay outside Git. Every 500 steps save model, FP32 master shards, optimizer shards and RNG state; final checkpoint is `final.pt`. To resume, a loader must restore all shards and recreate/skip the deterministic sampler; no automatic resume is implemented in this launch.

## Submission

From this experiment directory at the published commit:

```bash
mkdir -p logs
git rev-parse HEAD > submitted_commit.txt
sbatch launch.sbatch
```

The launcher checks source hashes and the exact submitted commit. It creates unique SwanLab runs in `liyikang24/llm_from_scratch`, with per-step losses, LR, gradient norm, tokens, speed, learned slopes, validation and final summary. SwanLab offline fallback preserves its local sync directory if networking fails. The launch does not alter assignment-3.
