"""Muon with signed powers on the Adam branch only. Model seeds 42, 43, 44. Common data seed 42."""

from pathlib import Path
import sys, os, math, json, time, hashlib
import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from train_01b_optimized import (
    Transformer,
    model_args_01b,
    configure_optimizers,
    get_lr_linear_decay,
    validate,
    iter_train_microbatches,
    cross_entropy_sum,
    USE_DEEP_GEMM,
    USE_FUSED_GATE_EPILOGUE,
    GLOBAL_BATCH,
    SEQ_LEN,
    PEAK_LR,
    MIN_LR,
    MICROBATCH,
    DATA_SEED,
)
from hybrid import Hybrid, B1, B2, EPS
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--index", type=int, choices=range(162), metavar="0..161", required=True)
parser.add_argument("--data-root", type=Path, required=True)
parser.add_argument("--initial", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
args_cli = parser.parse_args()
DATA = args_cli.data_root
T = 3815
SNAP = {0, 1, 5, 10, 25, 50, 382, T, *range(100, 3801, 100)}
INDEX = args_cli.index
grid = json.loads((ROOT / "grid.json").read_text())
assert 0 <= INDEX < len(grid)
cfg = grid[INDEX]
assert isinstance(cfg["id"], str) and cfg["id"] and "/" not in cfg["id"]
assert math.isfinite(cfg["p"]) and cfg["p"] > 0
assert cfg["c"] is None or (math.isfinite(cfg["c"]) and cfg["c"] > 0)
JOB = os.environ.get("SLURM_JOB_ID", "local")
OUT = args_cli.output_dir
MODE = "hybrid_power_tensor"
ARM = "Tensor"
SEED = cfg["seed"]
assert SEED in (42, 43, 44)
fingerprints = json.loads((ROOT / "fingerprints.json").read_text())
INIT_SHA = fingerprints["initial"][str(SEED)]
INITIAL = args_cli.initial


def record(obj):
    line = json.dumps(obj, allow_nan=False)
    with (OUT / "steps.jsonl").open("a") as f:
        f.write(line + "\n")


def check_finite(rank, step, **values):
    # loss, validation and gradient norm have already been reduced across all ranks.
    if all(math.isfinite(v) for v in values.values()):
        return
    msg = dict(
        step=step,
        job=JOB,
        config=cfg,
        **{k: v if math.isfinite(v) else str(v) for k, v in values.items()},
    )
    if rank == 0:
        (OUT / "diverged.json").write_text(json.dumps(msg, indent=1, allow_nan=False))
        print("DIVERGED", msg, flush=True)
    dist.barrier()
    raise FloatingPointError(msg)


def run(device):
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 4 and GLOBAL_BATCH == 32 and MICROBATCH == 2 and DATA_SEED == 42
    assert (
        (B1, B2, EPS) == (0.9, 0.95, 1e-8)
        and PEAK_LR == 0.01
        and MIN_LR == 3e-5
        and SEQ_LEN == 16384
    )
    torch.manual_seed(SEED)
    if USE_DEEP_GEMM and torch.cuda.get_device_capability(device) == (9, 0):
        import deep_gemm

        deep_gemm.use_deterministic_algorithms(True)
    ck = torch.load(INITIAL, mmap=True, weights_only=True, map_location="cpu")
    assert (
        ck["step"] == 0 and ck["training"]["seed"] == SEED and ck["training"]["world_size"] == world
    )
    assert ck["training"]["peak_lr"] == 0.01 and ck["training"]["data_seed"] == 42
    args = model_args_01b("partial", dtype=torch.bfloat16, pad_lm_head=True)
    with torch.device(device):
        model = Transformer(args)
    model.load_state_dict(ck["model"], strict=True)
    matrices = {}
    for block in model.layers:
        a, f = block.attn, block.mlp
        for mod in (a.q_proj, a.k_proj, a.v_proj):
            matrices[mod.weight] = args.head_dim
        for mod in (a.o_proj, a.g_proj, f.gate_proj, f.up_proj, f.down_proj):
            matrices[mod.weight] = None
    net, opts = configure_optimizers(model, args.head_dim, device)
    named = dict(model.named_parameters())
    assert len(named) == 75 and sum(ck["model"][key].numel() for key in named) == 104657664
    decay = {
        k: 0.1 if p in matrices or p is model.lm_head.weight else 0.0 for k, p in named.items()
    }
    assert sum(d > 0.0 for d in decay.values()) == 49
    entries = [
        (k, net.main_weight(p), decay[k]) for k, p in named.items() if net.owner_of(p) == rank
    ]
    assert len(entries) == len(net.main_weights)
    with torch.no_grad():
        for k, p, _ in entries:
            source = ck["model"][k]
            p[: source.shape[0]].copy_(source)
            if k == "lm_head.weight":
                p[args.vocab_size :].zero_()
        net.copy_to_model()
    opt = Hybrid([(k, p) for k, p, _ in entries], opts, cfg["p"], cfg["c"], rank, OUT)
    it = iter_train_microbatches(DATA, SEQ_LEN, T * 2, rank, world, seed=DATA_SEED)
    recipe = dict(
        ck["training"],
        optimizer=MODE,
        eps=EPS,
        beta1=B1,
        beta2=B2,
        clip=1.0,
        decay_by_parameter=decay,
        initial=str(INITIAL),
        physical_vocab=model.lm_head.weight.shape[0],
        moment_dtype="float32",
        stats_steps=sorted(SNAP - {0}),
        job=JOB,
        index=INDEX,
        id=cfg["id"],
        p=cfg["p"],
        c=cfg["c"],
        config=cfg,
        arm=ARM,
        rule="Muon unchanged; Adam adaptive term c*norm(u)*phi_p(u)/norm(phi_p(u)) separately per unpadded tensor, zero maps to zero",
        scaling="individual L2 matching for 27 unpadded Adam tensors before c",
        muon_momentum=0.95,
        muon="moonlight-pe8",
        shadow_adam="off",
        decay_uses_base_lr=True,
        initial_sha256=INIT_SHA,
    )
    if rank == 0:
        OUT.mkdir(exist_ok=False)
        (OUT / "recipe.json").write_text(json.dumps(recipe, indent=1))
        print("START", JOB, MODE, cfg, "eps", EPS, "steps", T, "source", INITIAL, flush=True)
    dist.barrier()
    state = net.model_state_dict()
    if rank == 0:
        state["lm_head.weight"] = state["lm_head.weight"][: args.vocab_size]
        assert all(torch.equal(v, ck["model"][k]) for k, v in state.items())
        sha = hashlib.sha256()
        for k in sorted(state):
            sha.update(state[k].contiguous().view(torch.uint8).numpy().tobytes())
        assert sha.hexdigest() == INIT_SHA
        print("INITIAL_CHECK_OK", sha.hexdigest(), flush=True)
    del state
    covered = torch.tensor(
        [len(entries), sum(ck["model"][k].numel() for k, _, _ in entries)], device=device
    )
    dist.all_reduce(covered)
    assert covered.tolist() == [75, 104657664]
    hashes = fingerprints["batches"]
    full_hash = hashlib.sha256()
    dist.barrier()

    def valid():
        return float(
            validate(net, DATA, SEQ_LEN, rank, world, device, loss_sum_fn=cross_entropy_sum)
        )

    init_loss = valid()
    check_finite(rank, 0, val=init_loss)
    if rank == 0:
        record(dict(step=0, val=init_loss))
        print("VAL", 0, init_loss, flush=True)
    start = time.perf_counter()
    for t in range(1, T + 1):
        if t in (1, 383):
            batch_hash = hashlib.sha256()
        net.train()
        torch.cuda.synchronize(device)
        dist.barrier()
        tic = time.perf_counter()
        net.clear_main_grads()
        count = torch.zeros((), dtype=torch.long, device=device)
        loss_sum = torch.zeros((), device=device)
        for _ in range(4):
            x, y = next(it)
            ids = x["input_ids"].numpy().tobytes()
            tgt = y.numpy().tobytes()
            full_hash.update(ids)
            full_hash.update(tgt)
            if t in (1, 383):
                batch_hash.update(ids)
                batch_hash.update(tgt)
            x["input_ids"] = x["input_ids"].to(device)
            x["cu_seqlens"] = x["cu_seqlens"].to(device)
            y = y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(**x)
                loss = cross_entropy_sum(logits, y, fused=True)
            net.backward(loss)
            count += y.ne(-100).sum()
            loss_sum += loss.detach()
            del logits, loss
        dist.all_reduce(loss_sum)
        dist.all_reduce(count)
        norm = net.reduce_and_clip_grads(count, max_norm=1.0)
        lr = get_lr_linear_decay(t, PEAK_LR, MIN_LR, 382, T)
        if t in (1, 383):
            assert batch_hash.hexdigest() == hashes[str(t)][rank]
            (OUT / f"batch{t}_{rank}.txt").write_text(batch_hash.hexdigest())
        loss_value = float(loss_sum / count)
        grad_value = float(norm)
        check_finite(rank, t, loss=loss_value, grad_norm=grad_value)
        u2, v2, r, scale, tensor_err_l2 = opt.step(lr, collect=(t in SNAP))
        net.copy_to_model()
        torch.cuda.synchronize(device)
        dist.barrier()
        sec = time.perf_counter() - tic
        data = dict(
            step=t, lr=lr, loss=loss_value, tokens=int(count), grad_norm=grad_value, seconds=sec
        )
        check_finite(rank, t, r=r, scale=scale, u2=u2, v2=v2)
        assert 0 <= tensor_err_l2 < 2e-6, (t, tensor_err_l2)
        data.update(
            tensor_err_l2=tensor_err_l2, r=r, scale=scale, u2=u2, v2=v2, effective_ratio=scale * r
        )
        if t % 200 == 0 or t in (382, T):
            data["val"] = valid()
            check_finite(rank, t, loss=loss_value, grad_norm=grad_value, val=data["val"])
            if rank == 0:
                print("VAL", t, data["val"], flush=True)
        if rank == 0:
            record(data)
            if t in SNAP or t % 50 == 0:
                print(
                    "STEP",
                    t,
                    "loss",
                    round(data["loss"], 6),
                    "norm",
                    round(data["grad_norm"], 6),
                    "sec",
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
    assert full_hash.hexdigest() == fingerprints["full"][rank]
    (OUT / f"full_hash_{rank}.txt").write_text(full_hash.hexdigest() + "\n")
    assert opt.time == T
    dist.barrier()
    if rank == 0:
        print("DONE", JOB, MODE, cfg["id"], flush=True)


if __name__ == "__main__":
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        run(device)
    finally:
        dist.destroy_process_group()
