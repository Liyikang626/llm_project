"""Collect A–H runs without loading checkpoints. Run python3 -B collect.py --seed 42.

Inputs: runs/G/s42/<job>/train.jsonl and recipe.json, metrics/G/s42/G.{csv,json}.
Only C at seed 42 can use the matched historical SWA16 FlexAttention reference
from reference_C (copied from ../swa16). A fresh C at this seed takes precedence when available.
Writes report/s42/{history.csv,summary.csv,paired.csv,val_loss.png}. A training
curve is never spliced with another job. Use --no-plot on a headless node without
matplotlib. Final scores are only taken from verified re-evaluations.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parent
MODES = tuple('ABCDEFGH')
PAIRS = dict(zip(MODES, (16, 8, 8, 16, 8, 8, 7, 7)))
LABELS = dict(zip(MODES, ('无', '无', '固定 ALiBi', '固定 ALiBi', '可学习 ALiBi',
                           '可学习正余弦', '可学习正余弦', '正余弦及频率')))
COLORS = dict(zip(MODES, ('#263448', '#788BA3', '#1772C0', '#8235AD',
                           '#BC6323', '#BB3466', '#008571', '#777703')))
SOURCES = {'climbmix': 128, 'megamath-web-pro': 64, 'swallowcode-v2': 64}
STEPS = (*range(200, 3801, 200), 3815)
REF_C = 'swa16_alibi'
REF_C_JOB = '184899'
REF_C_SHA = '758ae99607e56272f9e68598f1a82ada4edf4cfd08cc0a0f54ee3c2336081301'


def require(value, msg):
    if not value:
        raise ValueError(msg)


def csv_dump(path, fields, entries):
    with path.open('w', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction='raise')
        writer.writeheader()
        writer.writerows(entries)


def evaluation(root, mode, seed, legacy):
    src = (root/'reference_C'/'metrics'/f'{REF_C}.json' if legacy else
           root/'metrics'/mode/f's{seed}'/f'{mode}.json')
    if not src.exists():
        return None
    rows = src.with_suffix('.csv')
    if not rows.exists():
        warnings.warn(f'Incomplete local copy, waiting for {rows}')
        return None
    meta = json.loads(src.read_text())
    label = REF_C if legacy else mode
    expected = dict(version='swa16-val-v1' if legacy else 'bias-swa-val-v1',
                    model=label, rope_mode=label, rows=256, seq_len=16384,
                    steps=3815, seed=seed, valid_tokens=4189795)
    if legacy:
        expected['checkpoint_sha256'] = REF_C_SHA
        meta['run_id'] = REF_C_JOB
    for k, v in expected.items():
        require(meta.get(k) == v, f'{src} {k} expected {v}, got {meta.get(k)}')
    require(hashlib.sha256(rows.read_bytes()).hexdigest() == meta['rows_sha256'], f'{rows} SHA256')
    with rows.open(encoding='utf-8-sig', newline='') as stream:
        table = list(csv.DictReader(stream))
    expected_rows = [(label, name, i) for name, count in SOURCES.items() for i in range(count)]
    require([(r['model'], r['source'], int(r['row'])) for r in table] == expected_rows,
            f'{rows} missing, duplicate or out-of-order row')
    values = np.array([float(r['nll_sum']) for r in table])
    counts = np.array([int(r['valid_tokens']) for r in table])
    require(counts.sum() == meta['valid_tokens'] and np.all((counts > 0) & (counts <= 16384))
            and np.all(np.isfinite(values) & (values >= 0)), f'{rows} invalid loss or count')
    np.testing.assert_allclose(values / counts, [float(r['val_loss']) for r in table], rtol=1e-12)
    np.testing.assert_allclose(values.sum()/counts.sum(), meta['val_loss'], rtol=1e-12)
    start = 0
    for name, count in SOURCES.items():
        sel = slice(start, start + count)
        np.testing.assert_allclose(values[sel].sum()/counts[sel].sum(),
                                   meta['by_source'][name]['val_loss'], rtol=1e-12)
        start += count
    return meta, values, counts


def history(root, mode, seed, meta, legacy):
    base = (root/'reference_C'/'runs'/REF_C if legacy else root/'runs'/mode/f's{seed}')
    paths = list(base.glob('*/train.jsonl'))
    if legacy:
        paths = [p for p in paths if p.parent.name == REF_C_JOB]
    if meta:
        paths = [p for p in paths if p.parent.name == str(meta['run_id'])]
    if not paths:
        return str(meta['run_id']) if meta else '', [], {}
    # A newer job may be a restart of a failed run. Resolve by job ID, never
    # concatenate logs. Once evaluated, the checkpoint identity takes priority.
    if len(paths) > 1:
        warnings.warn(f'{base}: multiple jobs, choosing latest job ID pending evaluation')
    path = max(paths, key=lambda p: (len(p.parent.name), p.parent.name))
    recipe = path.with_name('recipe.json')
    if recipe.exists():
        spec = json.loads(recipe.read_text())
        for key, val in dict(rope_mode=REF_C if legacy else mode, seed=seed, steps=3815, global_batch=32,
                             seq_len=16384, data_seed=42).items():
            require(spec.get(key) == val, f'{recipe} {key} expected {val}, got {spec.get(key)}')
    records, curve = [], {}
    with path.open() as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.endswith('\n'):
                # A snapshot may end during an in-progress write.
                break
            item = json.loads(line)
            t = item['step']
            require(t == lineno and t <= 3815 and math.isfinite(item['train/loss']),
                    f'{path} bad training data at line {lineno}')
            if t in STEPS:
                require(math.isfinite(item['val/loss']), f'{path} invalid validation at {t}')
                curve[t] = item['val/loss']
            records.append(item)
    return path.parent.name, records, curve


def paired(evals, out):
    """By-source paired row bootstrap. Intervals exclude training randomness."""
    keys = list(evals)
    cols = ['mode', 'reference', 'delta', 'p025', 'p975', 'rows_lower', 'resamples']
    records = []
    if len(keys) >= 2:
        first = evals[keys[0]]
        for m in keys:
            require(evals[m][0]['validation_sha256'] == first[0]['validation_sha256'],
                    f'{m} evaluation source hashes differ')
            np.testing.assert_array_equal(evals[m][2], first[2])
        count = first[2]
        values = np.column_stack([evals[k][1] for k in keys])
        n = 10000
        rng = np.random.default_rng(42)
        weights = np.concatenate([rng.multinomial(size, np.full(size, 1/size), n)
                                  for size in SOURCES.values()], axis=1).astype(float)
        sims = np.einsum('ij,jk->ik', weights, values) / np.einsum('ij,j->i', weights, count)[:, None]
        require(np.all(np.isfinite(sims)), 'Invalid bootstrap')
        for a, b in itertools.combinations(range(len(keys)), 2):
            diff = values[:, b] - values[:, a]
            lo, hi = np.quantile(sims[:, b] - sims[:, a], [.025, .975])
            records.append(dict(mode=keys[b], reference=keys[a], delta=diff.sum()/count.sum(),
                                p025=lo, p975=hi, rows_lower=int((diff < 0).sum()), resamples=n))
    csv_dump(out/'paired.csv', cols, records)


def plot(out, seed, histories, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    candidates = ('Hiragino Sans GB', 'PingFang SC', 'Noto Sans CJK SC', 'Microsoft YaHei', 'SimHei')
    cn = next((name for name in candidates if name in fonts), None)
    en = cn is None
    if en:
        cn = 'DejaVu Sans'
    matplotlib.rcParams.update({'font.family': [cn, 'DejaVu Sans'], 'axes.unicode_minus': False,
                                'text.color': '#173146', 'axes.labelcolor': '#425B70',
                                'xtick.color': '#425B70', 'ytick.color': '#425B70'})
    fig = plt.figure(figsize=(16, 9), facecolor='white')
    fig.text(.052, .937, '0.1B   /   SWA 512      旋转频率与位置偏置的验证损失', fontsize=21)
    done = sum(r['val_loss'] != '' for r in summary)
    fig.text(.052, .888, f'种子 {seed}     ·     每组 3,815 步     ·     {done}/8 组完成重载复评'
             '     ·     损失单位为 nats/token，越低越好', fontsize=12, color='#47627A')
    common = {}
    # Compare to the available matched baseline until A has a complete curve.
    ref = 'C' if len(histories['A']) < len(histories['C']) else 'A'
    for mode in MODES:
        shared = sorted(histories[mode].keys() & histories[ref].keys())
        common[mode] = {t: 1000*(histories[mode][t] - histories[ref][t]) for t in shared}
    others = [max(v) for m, v in common.items() if m != ref and v]
    if not others:
        common[ref] = {}
    zoom = bool(others) and min(others) >= 2400
    if zoom:
        common = {m: {t: v for t, v in vals.items() if t >= 2000} for m, vals in common.items()}
    subtitle = ('第 2,000 步起，' if zoom else '') + f'相对 {ref} 的损失差  × 1,000'
    for index, (title, data) in enumerate([('验证损失', histories), (subtitle, common)]):
        ax = fig.add_axes([.067, .535 - .391*index, .515, .271])
        ax.set_title(title, loc='left', fontsize=13, pad=12)
        if index and zoom:
            ax.set_xlim(1960, 3880)
            ax.set_xticks([2000, 2400, 2800, 3200, 3600, 3815])
        else:
            ax.set_xlim(140, 3930)
            ax.set_xticks([200, 800, 1400, 2000, 2600, 3200, 3815])
        ax.grid(axis='y', color='#DFE8EF')
        ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.spines['bottom'].set_color('#C4D2DD')
        ax.tick_params(length=0, pad=6)
        if index:
            ax.set_xlabel('训练步数', labelpad=8)
        for mode, points in data.items():
            if points:
                ax.plot(list(points), list(points.values()), color=COLORS[mode], linewidth=1.6,
                        marker='o', markersize=3, linestyle='--' if mode in ('B', 'D', 'H') else '-')
        if not any(points for m, points in data.items() if index == 0 or m != ref):
            ax.set_yticks([])
            ax.text(.5, .54, '等待共同验证点' if index else '等待首次验证', fontsize=14,
                    transform=ax.transAxes, ha='center', color='#718799')
    table = fig.add_axes([.617, .145, .355, .673])
    table.axis('off')
    table.set_xlim(0, 1)
    table.set_ylim(0, 1)
    for x, txt, align in [(.00, '组', 'left'), (.13, '频率', 'left'), (.27, '附加偏置', 'left'),
                          (.748, '进度', 'right'), (.996, '复评损失', 'right')]:
        table.text(x, .977, txt, fontsize=12, ha=align, va='center', color='#456379')
    for i, row in enumerate(summary):
        m = row['mode']
        y = .89 - .103*i
        table.axhline(y+.05, color='#DFE8EF', linewidth=.9)
        table.plot([0, .047], [y, y], color=COLORS[m], linewidth=2.7,
                   linestyle='--' if m in ('B', 'D', 'H') else '-')
        table.text(.067, y, m, va='center', fontsize=12, color=COLORS[m], weight='bold')
        table.text(.13, y, row['frequencies'], va='center', fontsize=11)
        table.text(.27, y, row['bias'], va='center', fontsize=11)
        step = str(row['logged_step']) if row['logged_step'] else '—'
        table.text(.748, y, step, va='center', ha='right', fontsize=11)
        score = f"{row['val_loss']:.6f}" if row['val_loss'] != '' else '—'
        table.text(.996, y, score, ha='right', va='center', fontsize=11, color=COLORS[m])
    table.text(0, .053, '曲线取自训练日志，差值按共同步骤配对。', fontsize=11, color='#47627A')
    table.text(0, .005, '复评按 256 行的有效预测目标数加权。', fontsize=11, color='#47627A')
    if any(row['source'] == 'swa16_alibi' for row in summary):
        fig.text(.617, .091, 'C 组复用同配置的历史训练任务 184899。', fontsize=11, color='#47627A')
    if en:
        from matplotlib.text import Text
        mapping = dict(zip(LABELS.values(), ('None','None','ALiBi','ALiBi','Learned slope','Learned sin/cos','Learned sin/cos','Sin/cos & freq.')))
        mapping.update({'0.1B   /   SWA 512      旋转频率与位置偏置的验证损失':'0.1B   /   SWA 512      Rotary frequencies and position biases',
                        '组':'ID','频率':'Pairs','附加偏置':'Bias','进度':'Step','复评损失':'Loss','训练步数':'Step',
                        '验证损失':'Validation loss','等待共同验证点':'Waiting for matched steps',
                        '等待首次验证':'Waiting for validation','曲线取自训练日志，差值按共同步骤配对。':'Differences use matched validation steps.',
                        '复评按 256 行的有效预测目标数加权。':'Reloaded loss over 256 rows, weighted by tokens.',
                        'C 组复用同配置的历史训练任务 184899。':'C uses the matched earlier run 184899.',
                        subtitle: ('From step 2,000, ' if zoom else '') + f'loss difference from {ref}  × 1,000'})
        for label in fig.findobj(Text):
            labeltxt=label.get_text()
            if labeltxt.startswith('种子 '):
                label.set_text(f'Seed {seed}    ·    3,815 steps    ·    {done} runs re-evaluated    ·    nats/token, lower is better')
            elif labeltxt in mapping:
                label.set_text(mapping[labeltxt])
    fig.savefig(out/'val_loss.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=Path, help='Defaults to <root>/report/s<seed>')
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()
    root, seed = args.root.resolve(), args.seed
    out = args.out or root/'report'/f's{seed}'
    out.mkdir(parents=True, exist_ok=True)
    evals, histories, summary = {}, {}, []
    for m in MODES:
        legacy = (m == 'C' and seed == 42 and not (root/'metrics/C/s42/C.json').exists()
                  and not any((root/'runs/C/s42').glob('*/train.jsonl'))
                  and (root/'reference_C/metrics/swa16_alibi.json').exists())
        scores = evaluation(root, m, seed, legacy)
        if scores:
            evals[m] = scores
        meta = scores[0] if scores else {}
        job, records, curve = history(root, m, seed, meta, legacy)
        histories[m] = curve
        timing = [rec['train/step_seconds'] for rec in records[20:]]
        row = dict(mode=m, seed=seed, job=job, source=REF_C if legacy else 'bias_swa',
                   frequencies=f'0–{PAIRS[m]-1}', bias=LABELS[m],
                   logged_step=len(records), last_val_step=max(curve, default=''),
                   last_logged_val=curve[max(curve)] if curve else '',
                   val_loss=meta.get('val_loss', ''), delta_A='', delta_C='',
                   **{s: meta['by_source'][s]['val_loss'] if scores else '' for s in SOURCES},
                   median_ms_after_step20=1000*statistics.median(timing) if timing else '',
                   checkpoint_sha256=meta.get('checkpoint_sha256', ''))
        summary.append(row)
    for row in summary:
        if row['val_loss'] != '':
            for ref in ('A', 'C'):
                if ref in evals:
                    row['delta_'+ref] = row['val_loss'] - evals[ref][0]['val_loss']
        print(f"{row['mode']} job={row['job'] or '-'} step={row['logged_step']} "
              f"val@{row['last_val_step'] or '-'}={row['last_logged_val'] or '-'} "
              f"reload={row['val_loss'] or '-'}")
    paired(evals, out)
    csv_dump(out/'summary.csv', summary[0].keys(), summary)
    csv_dump(out/'history.csv', ['step', *MODES],
             [dict(step=t, **{m: histories[m].get(t, '') for m in MODES}) for t in STEPS
              if any(t in curve for curve in histories.values())])
    if not args.no_plot:
        plot(out, seed, histories, summary)


if __name__ == '__main__':
    main()
