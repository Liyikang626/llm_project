"""从 32 个模型的全量或分组参数 Gram 矩阵估计 PR。仅依赖 NumPy。"""

import csv
import itertools
import json
from pathlib import Path
import numpy as np
from endpoint_dimension import estimate, summarize

root = Path(__file__).resolve().parent
val = json.loads((root / "validation32.json").read_text())["loss_by_seed"]
with np.load(root / "global.npz", allow_pickle=False) as archive:
    data = {k: archive[k] for k in archive.files}
seeds = data["labels"].tolist()
assert seeds == [str(i) for i in range(42, 74)]
steps = data["steps"].tolist()
names = ["embedding", "lm_head", "attention", "mlp", "rmsnorm"]
counts = [25191168, 25191168, 25952256, 28311552, 11520]
parts = dict(zip(names, counts))
total = sum(counts)
assert total == 104657664
groups = {
    "full": names,
    "attention_mlp": ["attention", "mlp"],
    "without_lm_head": [n for n in names if n != "lm_head"],
    "without_embedding": [n for n in names if n != "embedding"],
    "without_vocab": ["attention", "mlp", "rmsnorm"],
    **{n: [n] for n in names},
}
# 枚举独立的四个 seed，并取三种配对。向量差内积可由 Gram 矩阵直接计算。
a, b, c, d = np.array(list(itertools.combinations(range(len(seeds)), 4))).T
i, j, k, l = map(np.concatenate, ((a, a, a), (b, c, d), (c, b, b), (d, d, c)))


def enumerate_pr(g):
    norms = np.diag(g)
    d1 = norms[i] + norms[j] - 2 * g[i, j]
    d2 = norms[k] + norms[l] - 2 * g[k, l]
    ab = g[i, k] - g[i, l] - g[j, k] + g[j, l]
    return (d1 * d2).sum() / np.square(ab).sum()


rows = []
for idx, t in enumerate(steps):
    base = {n: data["gram_" + n][idx] for n in names}
    assert np.allclose(sum(base.values()), data["gram"][idx], rtol=1e-11, atol=1e-10)
    losses = [val[s][str(t)] for s in seeds if str(t) in val[s]]
    assert len(losses) in (0, 32)
    for tag, fields in groups.items():
        g = sum(base[n] for n in fields)
        assert np.isfinite(g).all() and np.allclose(g, g.T)
        assert np.linalg.eigvalsh(g).min() >= -1e-7
        row = dict(
            step=t,
            group=tag,
            parameters=sum(parts[n] for n in fields),
            n_seeds=len(seeds),
            val_loss_mean=np.mean(losses) if losses else None,
            val_loss_sd=np.std(losses, ddof=1) if losses else None,
        )
        if np.ptp(g) == 0:
            assert tag == "rmsnorm" and t == 0
            row["total_variance"] = 0.0
        else:
            est = summarize(g)
            pr = est["four_seed_pr"]
            brute = enumerate_pr(g)
            assert np.isclose(pr, brute, rtol=1e-7), (tag, t, pr, brute)
            row.update(
                total_variance=est["total_variance"],
                sample_pr=est["sample_pr"],
                population_pr_est=pr,
                loo_min=est["leave_one_out_range"][0],
                loo_max=est["leave_one_out_range"][1],
                pr_seeds46_73=estimate(g[4:, 4:])["four_seed_pr"],
                pr_seeds42_57=estimate(g[:16, :16])["four_seed_pr"],
                pr_seeds58_73=estimate(g[16:, 16:])["four_seed_pr"],
            )
        rows.append(row)
out = root / "endpoint-01b.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print("Verified", len(rows), "rows,", len(steps), "steps.")
for tag in ["full", "attention_mlp", "embedding", "lm_head"]:
    print(tag, [round(r["population_pr_est"]) for r in rows if r["group"] == tag])
    for r in rows:
        if r["step"] in (100, 2000) and r["group"] == tag:
            print(
                tag,
                r["step"],
                *[
                    round(r[k])
                    for k in [
                        "pr_seeds42_57",
                        "pr_seeds58_73",
                        "pr_seeds46_73",
                        "loo_min",
                        "loo_max",
                    ]
                ]
            )
