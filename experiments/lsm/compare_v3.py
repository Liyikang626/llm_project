"""Create summary.csv and report.md from available E/F/G/H logs, optionally B.

python3 compare_v3.py runs/first500 --baseline runs/lsm_3815_full/B
Standard library only. Partial logs are allowed for monitoring. For strict
checks on finished 500-step jobs use audit_v3.py.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


LABELS = {
    "B": "原始分散全局头",
    "E": "缩窄 FFN",
    "F": "无显式递推",
    "G": "递推，无显式读取反馈",
    "H": "完整 LSM-v3",
}
TRAIN = (
    "train/loss", "train/lr", "train/total_input_tokens", "train/valid_tokens",
    "train/cumulative_valid", "train/batch_crc", "train/grad_norm_before_clip",
    "train/tokens_per_s", "train/step_seconds", "train/total_seconds",
)
KEYS = ("variant", "seed", "data_seed", "logical_parameters", "steps", "tiny")
POSITIONS = ("1-32", "33-128", "129-512", "513-2048", "2049-8192", "8193+")
PAIRS = ("BE", "EF", "FH", "GH", "BH")


def read_run(folder, group, issues, limit=None):
    cfg, rows = {}, {}
    try:
        cfg = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
        if not isinstance(cfg, dict) or cfg.get("variant") != group:
            raise ValueError("variant 与目录不匹配")
        with (folder / "metrics.jsonl").open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    step = obj.pop("step") if isinstance(obj, dict) else None
                    if type(step) is not int or step < 0:
                        raise ValueError("step 无效")
                    if limit is not None and step > limit:
                        continue
                    if step in rows:
                        raise ValueError("重复 step")
                    row = {k: v for k, v in obj.items() if type(v) in (int, float) and math.isfinite(v)}
                    if len(row) != len(obj):
                        issues.append(f"{group} 第 {number} 行已忽略非数值或非有限值。")
                    rows[step] = row
                except (KeyError, ValueError) as exc:
                    issues.append(f"{group} 第 {number} 行未纳入汇总（{exc}）。")
    except (OSError, ValueError) as exc:
        issues.append(f"{group} 读取失败（{exc}）。")
        return {}, {}
    if not rows:
        issues.append(f"{group} 暂无指标。")
    elif sorted(rows) != list(range(max(rows) + 1)):
        issues.append(f"{group} 从第 0 步到末次记录存在缺步。")
    return cfg, dict(sorted(rows.items()))


def inspect(recipes, runs, issues):
    for key in ("seed", "data_seed", "steps", "global_batch", "seq_len", "peak_lr", "min_lr",
                "warmup", "every", "probe_pairs", "world_size", "data_root", "tiny"):
        values = {g: cfg.get(key) for g, cfg in recipes.items()}
        if len(set(values.values())) > 1:
            issues.append(f"配方 {key} 有差异（{values}）。")
    for key in ("train/batch_crc", "train/total_input_tokens", "train/cumulative_valid",
                "train/valid_tokens", "train/lr", "probe/tokens", "icl/n"):
        observed = {}
        for run in runs.values():
            for step, row in run.items():
                if key in row:
                    observed.setdefault(step, set()).add(row[key])
        diff = [s for s, values in observed.items() if len(values) > 1]
        if diff:
            issues.append(f"{key} 有 {len(diff)} 个步数不一致，最早在第 {min(diff)} 步。")


def write_csv(root, recipes, runs):
    meta = ("group", "step", *KEYS)
    preferred = (*TRAIN, "val/loss", "probe/loss", "probe/tokens")
    recorded = {k for run in runs.values() for row in run.values() for k in row}
    extra = sorted(recorded - set(preferred) - set(meta))
    with (root / "summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=(*meta, *preferred, *extra))
        writer.writeheader()
        for g, run in runs.items():
            info = {k: recipes[g].get(k) for k in KEYS}
            for step, row in run.items():
                writer.writerow({**row, **info, "group": g, "step": step})


def table(out, header, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"
    out.extend((line(header), line(["---"] + ["---:"] * (len(header) - 1))))
    out.extend(line(row) for row in rows)
    out.append("")


def fmt(value, spec=".6g"):
    return "—" if value is None else format(value, spec)


def report(root, recipes, runs, issues):
    out = ["# LSM-v3 训练汇总", ""]
    if any(c.get("tiny") for c in recipes.values()):
        out += ["**包含 tiny 合成数据，仅用于检查运行流程。**", ""]
    if issues:
        out += ["## 数据提示", "", *(f"- {issue}" for issue in issues), ""]
    out += ["以实际记录为准，缺测以 — 表示。吞吐为已记录训练步的中位数。"
            "所有训练步和逐层、逐组探针读数见 [summary.csv](summary.csv)。", ""]
    body = []
    for g, run in runs.items():
        speeds = [r["train/tokens_per_s"] for r in run.values() if r.get("train/tokens_per_s", 0) > 0]
        end = max(run)
        body.append([g, LABELS[g], fmt(recipes[g].get("logical_parameters"), ","),
                     end, fmt(run[end].get("train/total_input_tokens"), ","),
                     fmt(run[end].get("train/cumulative_valid"), ","),
                     fmt(median(speeds), ",.0f") if speeds else "—"])
    table(out, ["组", "设计", "逻辑参数", "末步", "输入 token", "有效 token", "token/s"], body)
    out += ["相同步数的 CE 差值按后组减前组计算，负值表示后组更低。E 的参数量较少。"
            "H−F 比较保留读取反馈时递推与差分读出的合计效果，H−G 比较反馈来源，H−B 衡量总变化。"
            "单种子差值仅供描述，前 500 步不代表完整训练结果。", ""]
    for key, title in (("val/loss", "验证集 CE"), ("probe/loss", "固定探针 CE")):
        out += [f"## {title}", ""]
        points = sorted({s for run in runs.values() for s, row in run.items() if key in row})
        pairs = [(a, b) for a, b in PAIRS if a in runs and b in runs]
        if not points:
            out.extend(["暂无观测。", ""])
            continue
        body = []
        for step in points:
            vals = {g: run.get(step, {}).get(key) for g, run in runs.items()}
            delta = [fmt(vals[b] - vals[a], "+.6f") if None not in (vals[a], vals[b]) else "—"
                     for a, b in pairs]
            body.append([step, *(fmt(v, ".6f") for v in vals.values()), *delta])
        table(out, ["步", *runs, *(f"{b}−{a}" for a, b in pairs)], body)
    out += ["## 最近共同探针", "", "chi、swap、ablate 为干预后 CE 减原 CE，单位为 nat/token。"
            "半衰期由保留系数换算，单位为 token。每项只在记录此项的组间取最近共同步。", ""]
    observed = {}
    for group, run in runs.items():
        for step, row in run.items():
            for k in row:
                if k.startswith(("train/", "val/")) or "/layer" in k:
                    continue
                observed.setdefault(k, {}).setdefault(group, set()).add(step)
    order = {f"position/{k}": i for i, k in enumerate(POSITIONS)}
    body = []
    for k in sorted(observed, key=lambda k: (order.get(k, len(order)), k)):
        common = set.intersection(*observed[k].values())
        s = max(common, default=None)
        body.append([k, s if s is not None else "—", *(fmt(r.get(s, {}).get(k)) for r in runs.values())])
    table(out, ["指标", "步", *runs], body)
    (root / "report.md").write_text("\n".join(out) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--baseline", type=Path, help="B directory containing recipe.json and metrics.jsonl")
    args = parser.parse_args()
    recipes, runs, issues = {}, {}, []
    for g in "EFGH":
        cfg, rows = read_run(args.root / g, g, issues)
        if rows:
            recipes[g], runs[g] = cfg, rows
    if not runs:
        parser.error("没有可汇总的 E/F/G/H 记录")
    if args.baseline:
        cfg, rows = read_run(args.baseline, "B", issues, max(max(r) for r in runs.values()))
        if rows:
            recipes, runs = {"B": cfg, **recipes}, {"B": rows, **runs}
    inspect(recipes, runs, issues)
    write_csv(args.root, recipes, runs)
    report(args.root, recipes, runs, issues)
    print(f"{args.root / 'summary.csv'} · {args.root / 'report.md'} · {len(issues)} 项提示")


if __name__ == "__main__":
    main()
