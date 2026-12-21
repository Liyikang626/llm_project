"""Summarize RUN_ROOT/{A,B,C,D}/{recipe.json,metrics.jsonl}. Standard library only."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


GROUPS = {"A": "Assignment 3", "B": "分散全局头", "C": "无显式双向耦合", "D": "完整 LSM-v2"}
REQUIRED = (
    "seed",
    "data_seed",
    "seq_len",
    "steps",
    "global_batch",
    "warmup",
    "peak_lr",
    "min_lr",
    "world_size",
    "logical_parameters",
)
OPTIONAL = (
    "tiny",
    "device",
    "rope_theta",
    "rope_dim",
    "every",
    "data_root",
    "probe_pairs",
    "probe_seed",
    "weight_decay",
    "micro_batch",
    "grad_clip",
    "optimizer",
    "val_tokens",
    "val_batches",
    "precision",
)
BUDGETS = ("train/total_input_tokens", "train/cumulative_valid")
TRAIN = (
    "train/loss",
    *BUDGETS,
    "train/valid_tokens",
    "train/step_seconds",
    "train/tokens_per_s",
    "train/lr",
    "train/grad_norm_before_clip",
)
CE = ("val/loss", "probe/loss")
SAMPLE = ("probe/tokens", "icl/rows", "icl/n", "icl/L50", "icl/L500", "icl/paired_se")
IMPACT = (
    "icl/L500-L50",
    *(f"{mode}/{head}" for mode in ("chi", "swap") for head in "LMS"),
    "coupling/cut_sm",
    "coupling/cut_ms",
    "coupling/cut_both",
    "coupling/interaction",
    "coupling/swap_sm",
    "coupling/swap_ms",
)
STATE = (
    "event/mean",
    "event/std",
    "event/p50",
    "event/p90",
    "event/p99",
    "event/gt_0.1",
    "event/gt_0.5",
    *(
        f"{name}/{h}"
        for name in ("half_life", "delta_t", "delta_t_std", "state_rms", "cue_rms")
        for h in (32, 256, 2048)
    ),
)


def read_run(folder, issues):
    group = folder.name
    try:
        recipe = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
        if not isinstance(recipe, dict):
            raise ValueError("配方格式应为 JSON 对象")
    except (OSError, ValueError) as exc:
        issues.append(f"{group} 无法读取配方（{exc}）。")
        recipe = {}
    if recipe and recipe.get("variant") != group:
        issues.append(f"{group} 目录与配方 variant={recipe.get('variant')} 不符。")

    rows = {}
    bad_lines = conflicts = invalid = 0
    try:
        with (folder / "metrics.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    if not isinstance(item, dict):
                        raise ValueError
                    step = item.pop("step", None)
                    if type(step) is not int or step < 0:
                        raise ValueError
                except ValueError:
                    bad_lines += 1
                    continue
                row = rows.setdefault(step, {})
                for key, value in item.items():
                    if type(value) not in (int, float):
                        continue
                    if not math.isfinite(value):
                        invalid += 1
                        row.pop(key, None)
                        continue
                    if key in row and row[key] != value:
                        conflicts += 1
                    row[key] = value
    except (OSError, UnicodeError) as exc:
        issues.append(f"{group} 日志读取不完整（{exc}）。")
    if bad_lines or conflicts or invalid:
        issues.append(
            f"{group} 忽略 {bad_lines} 行无效记录、{invalid} 个非有限值。同一步有 "
            f"{conflicts} 个冲突字段，以最后记录为准。"
        )
    return recipe, {s: r for s, r in sorted(rows.items()) if r}


def check_runs(recipes, runs):
    issues = []
    for key in (*REQUIRED, *OPTIONAL):
        vals = [recipe.get(key) for recipe in recipes.values()]
        if key in OPTIONAL and all(v is None for v in vals):
            continue
        if None in vals or any(v != vals[0] for v in vals):
            details = "，".join(f"{g}={v if v is not None else '缺失'}" for g, v in zip(recipes, vals))
            issues.append(f"配方字段 {key} 未对齐（{details}）。")
    for key in (*BUDGETS, "train/batch_crc", "train/lr", "probe/tokens", "icl/n"):
        by_step = {}
        for run in runs.values():
            for step, row in run.items():
                if key in row:
                    by_step.setdefault(step, set()).add(row[key])
        mismatch = [s for s, values in by_step.items() if len(values) > 1]
        if mismatch:
            issues.append(f"同一步的 {key} 在 {len(mismatch)} 处不一致，最早为 step {min(mismatch)}。")
    return issues


def aligned(runs, key):
    """Align separately for each observation. A/B may have no state metrics."""
    seen = {g: {s for s, row in run.items() if key in row} for g, run in runs.items()}
    groups = [g for g in seen if seen[g]]
    steps = sorted(set.intersection(*(seen[g] for g in groups))) if groups else []
    return groups, steps


def write_csv(root, recipes, runs):
    preferred = (*TRAIN, *CE, *SAMPLE, *IMPACT, *STATE)
    keys = {k for run in runs.values() for row in run.values() for k in row}
    meta = ("group", "variant", "seed", "data_seed", "step")
    extra = sorted(keys - set(preferred) - set(meta))
    with (root / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(*meta, *preferred, *extra))
        writer.writeheader()
        for group, run in runs.items():
            info = {k: recipes[group].get(k) for k in ("variant", "seed", "data_seed")}
            for step, row in run.items():
                writer.writerow({**row, **info, "group": group, "step": step})


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value, int) or (abs(value) >= 1000 and value.is_integer()):
        return f"{value:,}"
    return f"{value:.6g}"


def table(out, headings, body):
    def line(parts):
        return "| " + " | ".join(str(c).replace("|", "\\|") for c in parts) + " |"

    out.extend([line(headings), line(["---"] + ["---:"] * (len(headings) - 1))])
    out.extend(line(row) for row in body)
    out.append("")


def comparison(out, runs, key, title):
    groups, steps = aligned(runs, key)
    out.extend([f"## {title}", ""])
    if not steps:
        out.extend(["有观测的组没有共同检查点。" if groups else "尚无观测。", ""])
        return
    last = steps[-1]
    out.extend(
        [
            f"{'、'.join(groups)} 共记录 {len(steps)} 个对齐点，最近一次为 step {last}。"
            "差值按后组减前组计算，负值表示后组交叉熵更低。",
            "",
        ]
    )
    pairs = [p for p in ("AB", "BC", "CD", "AD") if all(g in groups for g in p)]
    body = []
    for s in steps:
        vals = {g: runs[g][s][key] for g in groups}
        body.append(
            [s, *(f"{v:.6f}" for v in vals.values()), *(f"{vals[b]-vals[a]:+.6f}" for a, b in pairs)]
        )
    table(out, ["step", *groups, *(f"{b}−{a}" for a, b in pairs)], body)


def dynamics(out, runs):
    out.extend(
        [
            "## 各指标最近的共同观测",
            "",
            "每项只在实际记录该项的组间对齐。单组测量只作描述。空格以 — 标出，完整的逐层读数见 CSV。"
            "半衰期以 token 计，反映递推系数的留存时间。",
            "",
            "- chi、swap 和 cut 为干预后减原始交叉熵，正值表示干预后损失上升。各组局部头数量不同，干预幅度也会不同。",
            "- interaction = cut_sm + cut_ms − cut_both，描述同一模型内两条路径的非加性。",
            "- ICL 取 L500 − L50。负值表示第 500 个位置的平均预测损失较低。paired_se 衡量窗口间的配对标准误，未覆盖训练种子的差异。",
            "",
        ]
    )
    body = []
    for key in (*SAMPLE, *IMPACT, *STATE):
        groups, steps = aligned(runs, key)
        if not groups:
            continue
        if steps:
            s = steps[-1]
            body.append([key, s, *(fmt(run.get(s, {}).get(key)) for run in runs.values())])
        else:
            body.append([key, "无交集", *(["—"] * len(runs))])
    if body:
        table(out, ["观测项", "step", *runs], body)
    else:
        out.extend(["暂无动态观测。", ""])

    out.extend(
        [
            "## 变化候选",
            "",
            "组内对每项取相邻实测点中绝对变化最大的一段，保留方向。"
            "各组观测间隔可能不同，变化量没有按时长归一化。"
            "这些区间只用于回查训练日志，单次波动无法证明相变。",
            "",
        ]
    )
    changes = []
    for group, run in runs.items():
        for key in (*CE, *IMPACT, "event/mean", "half_life/32", "half_life/256", "half_life/2048"):
            points = [(s, row[key]) for s, row in run.items() if key in row]
            if len(points) < 2:
                continue
            (s, v), (t, w) = max(zip(points, points[1:]), key=lambda pair: abs(pair[1][1] - pair[0][1]))
            if w != v:
                changes.append([group, key, f"{s} → {t}", fmt(v), fmt(w), f"{w-v:+.5g}"])
    if changes:
        table(out, ["组", "观测项", "step 区间", "起点", "终点", "变化"], changes)
    else:
        out.extend(["未记录到同一指标两次不同的有效读数。", ""])


def plot(root, runs):
    """Generate a static SVG with independent axes and real training-step spacing."""
    panels = []
    for key in ("val/loss", "icl/L500-L50", "chi/S", "coupling/interaction"):
        groups, steps = aligned(runs, key)
        if len(steps) >= 2:
            panels.append((key, groups, steps))
    if not panels:
        return False
    colors = dict(zip(GROUPS, ("#485973", "#ba5a23", "#6352bf", "#008572")))
    height = 48 + len(panels) * 204
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 {height}" width="820" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<g font-family="system-ui,sans-serif" fill="#233146" font-size="13">',
        '<text x="20" y="29" font-weight="600">LSM-v2 · training step</text>',
    ]
    for i, group in enumerate(runs):
        x = 560 + 62 * i
        svg.append(f'<text x="{x}" y="29" fill="{colors[group]}" font-weight="bold">● {group}</text>')
    for i, (key, groups, steps) in enumerate(panels):
        top = 83 + i * 204
        vals = [runs[g][s][key] for g in groups for s in steps]
        low, high = min(vals), max(vals)
        pad = (high - low) * 0.08 or max(abs(low) * 0.02, 1e-6)
        low, high = low - pad, high + pad
        svg.append(f'<text x="20" y="{top-13}" font-weight="600">{key}</text>')
        for j in range(5):
            y = top + 32 * j
            val = high - j * (high - low) / 4
            tick = round(steps[0] + j * (steps[-1] - steps[0]) / 4)
            svg.append(f'<path d="M110 {y}H782" stroke="#e2e8f0"/>')
            svg.append(f'<text x="100" y="{y+4}" text-anchor="end" font-size="11">{val:.6g}</text>')
            if j in (0, 4) or steps[-1] - steps[0] >= 4:
                svg.append(f'<text x="{110+168*j}" y="{top+150}" text-anchor="middle">{tick}</text>')
        for group in groups:
            coords = []
            for step in steps:
                x = 110 + 672 * (step - steps[0]) / (steps[-1] - steps[0])
                y = top + 128 * (high - runs[group][step][key]) / (high - low)
                coords.append(f"{x:.2f},{y:.2f}")
            svg.append(
                f'<polyline points="{" ".join(coords)}" stroke="{colors[group]}" '
                'stroke-width="2" stroke-linejoin="round" fill="none"/>'
            )
    svg.append("</g></svg>")
    (root / "curves.svg").write_text("\n".join(svg), encoding="utf-8")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path, metavar="RUN_ROOT")
    root = parser.parse_args().run_root
    if not root.is_dir():
        parser.error(f"找不到运行目录 {root}")
    recipes, runs, issues = {}, {}, []
    for group in GROUPS:
        if not (root / group).is_dir():
            issues.append(f"缺少 {group} 组目录。")
            continue
        recipes[group], run = read_run(root / group, issues)
        if run:
            runs[group] = run
        else:
            issues.append(f"{group} 没有可用的数值记录。")
    issues.extend(check_runs(recipes, runs))
    write_csv(root, recipes, runs)
    out = ["# LSM-v2 第一阶段实验", "", "## 数据与配方核对", ""]
    if any(recipe.get("tiny") for recipe in recipes.values()):
        out[0] += " · 合成数据流程测试"
        out[1:2] = ["", "**含微型 CPU 合成数据。仅检查工程流程，不能据此比较模型效果。**", ""]
    if issues:
        out.extend(["存在以下缺口或差异。表中差值仅作描述，不能直接归因于架构。", ""])
        out.extend(f"- {issue}" for issue in issues)
    else:
        out.append(
            "四组的已检查配方字段一致，日志中同一步已记录的批次校验值、token 数与学习率未发现冲突。"
        )
    out.extend(
        [
            "",
            "按各指标实际出现的训练步对齐，未补齐缺测值。"
            "请同时核对输入与有效 token 预算。训练吞吐和步时取各组所有已记录训练步的中位数。"
            "逐步数据和逐层观测见 [summary.csv](summary.csv)。",
            "",
        ]
    )
    body = []
    for group, name in GROUPS.items():
        run = runs.get(group, {})
        budget = [next((row[k] for row in reversed(run.values()) if k in row), None) for k in BUDGETS]
        counts = [sum(k in row for row in run.values()) for k in CE]
        speed = []
        for key in ("train/tokens_per_s", "train/step_seconds"):
            values = [row[key] for row in run.values() if key in row and row[key] > 0]
            speed.append(fmt(median(values)) if values else "—")
        body.append([group, name, max(run, default="—"), *map(fmt, budget), *counts, *speed])
    table(
        out,
        ["组", "架构", "末步", "输入 token", "有效 token", "验证次数", "探针次数", "token/s", "秒/步"],
        body,
    )
    if plot(root, runs):
        out.extend(["![共同观测点的训练曲线](curves.svg)", ""])
    comparison(out, runs, "val/loss", "验证集交叉熵")
    comparison(out, runs, "probe/loss", "固定探针交叉熵")
    dynamics(out, runs)
    (root / "report.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{root / 'report.md'} · {root / 'summary.csv'} · {len(issues)} 项提示")


if __name__ == "__main__":
    main()
