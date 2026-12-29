#!/usr/bin/env python3
"""Build the six RoPE comparison sheets. Requires Pillow and macOS fonts.

Usage: python3 render_layers.py [--input data/summary.csv] [--output figures]
       python3 render_layers.py --layer 1
"""
import argparse
import csv
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK, SUB, GREY = '#162e40', '#435c6e', '#516c7b'
RULE, SKY, WHITE = '#d2dfe5', '#f2f7f9', '#ffffff'
MODELS = {
    'baseline': ('Partial RoPE', 16, '#006b61', '#e3f5f1', '#99dbcc'),
    'full':     ('Full RoPE',    64, '#354f9a', '#ebeffb', '#b2c4fa'),
}
FONT_PATH = Path('/System/Library/Fonts')
FONTS = {
    'cn': ('Hiragino Sans GB.ttc', 0),
    'bold': ('Hiragino Sans GB.ttc', 2),
    'num': ('Menlo.ttc', 0),
    'symbol': ('Menlo.ttc', 1),
    'title': ('Avenir Next.ttc', 2),
    'heavy': ('Avenir Next.ttc', 0),
}

# Each block holds three query heads, sharing one KV head.
M, GUTTER, KV_GAP, TABLE = 68, 22, 54, 722
GROUP = TABLE * 3 + GUTTER * 2
WIDTH = 2 * M + 2 * GROUP + KV_GAP
ROW, NAME, COL, KV, MODEL_GAP = 41, 68, 54, 76, 24
TOP, MID, FOOT = 406, 62, 182
HALF = KV + 2 * (NAME + COL) + MODEL_GAP + 80 * ROW
HEIGHT = TOP + 2 * HALF + MID + FOOT
# Numeric right edges (px), measured from the start of a table.
RIGHTS = (55, 277, 500, 708)


@lru_cache(maxsize=None)
def font(key, size):
    file, idx = FONTS[key]
    return ImageFont.truetype(str(FONT_PATH / file), size=size, index=idx)


def number(v, group=False):
    """Display six significant digits or more, with at most 12 characters."""
    if v is None:
        return 'NA'
    if v == 0:
        return '0'
    digits = max(2 if group else 0, 5 - math.floor(math.log10(v)))
    result = format(v, (',' if group else '') + f'.{digits}f')
    return result if len(result) <= 12 else f'{v:.5e}'


def read_summary(path):
    rows, counts = {}, {}
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            model = r['model']
            if model not in MODELS:
                continue
            l, h, kv, i = (int(r[k]) for k in ('layer', 'head', 'kv_head', 'i'))
            n = int(r['n_pairs'])
            k = (l, h, model, i)
            if (not 1 <= l <= 6 or not 0 <= h < 12 or kv != h // 3
                    or not 0 <= i < MODELS[model][1] or k in rows
                    or n <= 0 or counts.setdefault(l, n) != n):
                raise ValueError(f'Invalid, inconsistent or duplicated record: {k}')
            theta, amp = float(r['theta']), float(r['C'])
            peak = None if r['a'].strip().lower() in {'na', 'nan', ''} else float(r['a'])
            if (not math.isfinite(amp) or amp < 0 or not math.isclose(
                    theta, 100000 ** (-i / MODELS[model][1]), rel_tol=2e-6)
                    or (peak is not None and not 0 < peak <= math.tau / theta * 1.000002)):
                raise ValueError(f'Invalid frequency, amplitude or peak: {k}')
            rows[k] = theta, amp, peak
    if len(rows) != 6 * 12 * 80:
        raise ValueError(f'Expected 5760 summary records across both datasets, found {len(rows)}.')
    return rows, counts


def render(layer, rows, count, highest, output):
    sheet = Image.new('RGB', (WIDTH, HEIGHT), WHITE)
    d = ImageDraw.Draw(sheet)

    def label(x, y, s, face='cn', size=32, color=INK, align='l'):
        ft = font(face, size)
        width = round(ft.getlength(s))
        if align == 'r':
            x -= width
        elif align == 'c':
            x -= width // 2
        # Use a representative glyph for each font so the baseline stays aligned.
        t = '国' if face in ('cn', 'bold') else '0'
        _, top, _, bottom = ft.getbbox(t)
        d.text((x, y - (top + bottom) // 2), s, font=ft, fill=color)
        return x + width

    right = WIDTH - M
    col1, col2 = MODELS['baseline'][2], MODELS['full'][2]
    d.rectangle((M, 39, M + GROUP - 1, 49), fill=col1)
    d.rectangle((M + GROUP, 39, right, 49), fill=col2)
    x = label(M, 99, '0.1B    /    RoPE', 'heavy', 37, col1)
    label(x + 40, 99, '验证集可见位置对汇总', 'bold', 34, col1)
    label(M, 184, f'第 {layer} 层   各频率的振幅与峰值位置', 'bold', 79)
    label(M + 1570, 116, '可见范围', 'bold', 34, SUB)
    label(M + 1570, 189, '同一文档内，当前位置及之前的所有位置' if layer == 4 else
          '同一文档内，当前位置及其之前最多 512 个位置', 'cn', 43)
    label(M + 2740, 116, '每个查询头的可见 token 对数量', 'bold', 34, SUB)
    label(M + 2740, 189, f'{count:,}', 'title', 56)
    label(right, 116, '位置编码基数', 'bold', 34, SUB, 'r')
    label(right, 189, '100,000', 'title', 56, INK, 'r')

    d.rectangle((M, 262, right, 362), fill=SKY)
    x = label(M + 24, 311, 'θᵢ', 'symbol', 38)
    label(x + 16, 311, '角频率（弧度 / token）', 'cn', 34, SUB)
    x = label(M + 624, 311, 'Cᵢ', 'symbol', 38)
    label(x + 16, 311, '先平均正余弦系数，再合成振幅', 'cn', 34, SUB)
    x = label(M + 1390, 311, 'aᵢ', 'symbol', 38)
    label(x + 16, 311, '首个大于零的峰值位置（token）', 'cn', 34, SUB)
    d.rectangle((M + 2160, 289, M + 2211, 306), fill=MODELS['baseline'][4])
    d.rectangle((M + 2160, 315, M + 2244, 332), fill=MODELS['full'][4])
    x = label(M + 2263, 311, '色条长度正比于', 'cn', 34, SUB)
    x = label(x + 17, 311, '√Cᵢ', 'symbol', 34, SUB)
    label(x + 13, 311, f'（六层最大振幅 {number(highest)}）', 'cn', 34, SUB)
    d.rectangle((M + 3408, 292, M + 3416, 330), fill=col1)
    label(M + 3438, 311, '绿标为两模型共有频率', 'cn', 34, SUB)
    x = label(right - 377, 311, 'i', 'symbol', 36)
    x = label(x + 3, 324, 'Full', 'title', 27)
    x = label(x + 12, 311, '= 4 × i', 'num', 36)
    label(x + 3, 324, 'Partial', 'title', 27)

    def table(x, y, h, model):
        title, nfreq, color, pale, band = MODELS[model]
        d.rectangle((x, y, x + TABLE - 1, y + NAME - 1), fill=color)
        label(x + 16, y + NAME // 2, f'Q {h:02d}', 'heavy', 37, WHITE)
        label(x + 176, y + NAME // 2, title, 'title', 35, WHITE)
        label(x + TABLE - 15, y + NAME // 2, f'{nfreq * 2} / 128', 'title', 31, WHITE, 'r')
        y += NAME
        d.rectangle((x, y, x + TABLE - 1, y + COL - 1), fill=pale)
        for s, edge in zip(('i', 'θᵢ', 'Cᵢ', 'aᵢ'), RIGHTS):
            label(x + edge, y + COL // 2, s, 'symbol', 30, color, 'r')
        y += COL
        for i in range(nfreq):
            theta, amp, peak = rows[layer, h, model, i]
            dy = y + i * ROW
            if (i // 4) % 2:
                d.rectangle((x, dy, x + TABLE - 1, dy + ROW - 1), fill='#f5f8fa')
            if i % 4 == 0:
                d.line((x, dy, x + TABLE - 1, dy), fill=RULE, width=1)
            if model == 'baseline' or i % 4 == 0:
                d.rectangle((x, dy + 6, x + 6, dy + ROW - 6), fill=col1)
            amount = round(213 * math.sqrt(amp / highest)) if highest else 0
            if amount:
                d.rectangle((x + 291, dy + 3, x + 290 + amount, dy + ROW - 3), fill=band)
            for val, edge, fg in zip((str(i), number(theta), number(amp), number(peak, True)),
                                      RIGHTS, (GREY, SUB, INK, INK)):
                if font('num', 28).getlength(val) > (209 if edge != 55 else 42):
                    raise ValueError(f'Cell too wide: {val}')
                label(x + edge, dy + ROW // 2, val, 'num', 28, fg, 'r')
        d.line((x, y + nfreq * ROW, x + TABLE - 1, y + nfreq * ROW), fill=RULE, width=2)

    for kv in range(4):
        x = M + (kv % 2) * (GROUP + KV_GAP)
        y = TOP + (kv // 2) * (HALF + MID)
        d.line((x, y, x + GROUP - 1, y), fill=INK, width=3)
        label(x + 5, y + 38, f'KV {kv}', 'heavy', 40)
        label(x + GROUP - 4, y + 38, f'Q {3*kv:02d}   –   Q {3*kv+2:02d}', 'title', 32, SUB, 'r')
        for j in range(3):
            h = 3 * kv + j
            xx = x + j * (TABLE + GUTTER)
            table(xx, y + KV, h, 'baseline')
            table(xx, y + KV + NAME + COL + 16 * ROW + MODEL_GAP, h, 'full')

    y = HEIGHT - FOOT
    label(M, y + 64, '表中数值来自归一化后、旋转前的查询和键。每个旋转平面的两维按前后半区配对，未旋转维度另计。', 'cn', 33, SUB)
    label(M + 2280, y + 64, 'Partial    /    baseline_0.1b_final.pt', 'title', 32, col1)
    label(M + 2280, y + 123, 'Full         /    rope_0.1b_full_seed42_3815steps_34641.pt', 'title', 32, col2)
    label(right, y + 64, '0 < aᵢ ≤ 2π / θᵢ', 'symbol', 35, INK, 'r')
    label(M, y + 123, '峰值位置按连续距离计算，可能超过注意力窗口。接近一个周期也可能表示接近零相位。', 'cn', 33, SUB)
    label(right, y + 123, 'NA 表示振幅为零，相位无定义', 'cn', 33, SUB, 'r')
    sheet.save(output, format='PNG', compress_level=6, dpi=(220, 220))
    sheet.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default=Path('data/summary.csv'), type=Path)
    parser.add_argument('--output', default=Path('figures'), type=Path)
    parser.add_argument('--layer', type=int, choices=range(1, 7))
    args = parser.parse_args()
    rows, counts = read_summary(args.input)
    highest = max(v[1] for v in rows.values())
    args.output.mkdir(parents=True, exist_ok=True)
    for layer in ([args.layer] if args.layer else range(1, 7)):
        output = args.output / f'layer_{layer}.png'
        render(layer, rows, counts[layer], highest, output)
        print(f'{output}  {WIDTH} x {HEIGHT}', flush=True)


if __name__ == '__main__':
    main()
