#!/usr/bin/env python3
"""Generate six RoPE + unrotated QK + ALiBi tables using the probe outputs.

python3 render.py                                  # compare both runs, all 6 layers
python3 render.py --models swa16_nope --layer 2    # inspect a single run
python3 render.py --models partial                 # corresponding 32-dim control
python3 render.py --models baseline                # original Assignment 3 model
python3 render.py --pair P001                      # same occurrence, all 6 layers

The default input is data/<mode>/{rope,dims,heads}.csv next to this file.
Fixed-pair rendering additionally uses fixed.npz. Only the aggregate comparison
is saved directly into figures/. Single-mode and pair views get subdirectories.
"""
import argparse
import csv
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
N, A, P, B = 'swa16_nope', 'swa16_alibi', 'partial', 'baseline'
MODES = (N, A)
CONTROLS = (P, B)
KEY = {N: 'N', A: 'A', P: 'P', B: 'B'}
COLOR = {N: '#006b61', A: '#354f9a', P: '#5f438f', B: '#80501d'}
PALE = {N: '#def4ee', A: '#e7edfd', P: '#f0eafb', B: '#fff1da'}
BARS = {N: '#a0dbce', A: '#b3c5f3', P: '#ccbbef', B: '#edc791'}
INK, SUB, RULE = '#182f42', '#485f72', '#cedae2'
PAPER, LIGHT, CLOUD = '#ffffff', '#eef3f7', '#f6f9fb'
GAIN, LOSS = (142, 204, 230), (250, 172, 128)
D16 = (*range(8, 16), *range(24, 32))
D96 = tuple(range(32, 128))

@dataclass
class Data:
    rope: dict
    dims: dict
    heads: dict
    pairs: dict
    pair_id: str = ''


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def require(cond, desc):
    if not cond:
        raise ValueError(desc)


def close(a, b):
    return math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-7)


def rotates_16(mode, layer):
    return mode in MODES and layer != 4


def opt_float(s):
    return None if s.strip().lower() in {'na', 'nan', ''} else float(s)


def load_summary(folder, modes):
    data = Data({}, {}, {}, {})
    for m in modes:
        for filename, store in [('rope', data.rope), ('dims', data.dims), ('heads', data.heads)]:
            for row in read_csv(folder / m / (filename + '.csv')):
                l, h, count = (int(row[k]) for k in ('layer', 'head', 'n_pairs'))
                k = m, l, h
                require(row['model'] == m and 1 <= l <= 6 and 0 <= h <= 11
                        and int(row['kv_head']) == h // 3 and count > 0
                        and data.pairs.setdefault(l, count) == count, f'Inconsistent metadata for {k}')
                if filename == 'rope':
                    i = int(row['i'])
                    k += (i,)
                    theta, c = (float(row[f]) for f in ['theta', 'C'])
                    a, rho = opt_float(row['a']), opt_float(row['rho'])
                    require(0 <= i < (8 if rotates_16(m, l) else 16) and
                            math.isclose(theta, 100000 ** (-i / 16), rel_tol=2e-6)
                            and math.isfinite(c) and c >= 0 and (a is None) == (c == 0)
                            and (a is None or 0 < a <= math.tau / theta * 1.000002)
                            and (c == 0 if rho is None else 0 <= rho <= 1.000002),
                            f'Bad RoPE values for {k}')
                    value = theta, c, a, rho
                elif filename == 'dims':
                    j = int(row['j'])
                    k += (j,)
                    group = 'alibi' if (m == A and l != 4 and j in D16) else 'nope'
                    value = float(row['mean_qk'])
                    require((j in D96 or (rotates_16(m, l) and j in D16)) and row['group'] == group
                            and math.isfinite(value), f'Bad unrotated dimension {k}')
                else:
                    value = {f: float(row[f]) for f in ('nope_sum', 'alibi_qk_sum', 'mean_distance',
                             'slope', 'mean_bias', 'bias_512', 'alibi_logit')}
                    require(all(map(math.isfinite, value.values())), f'Bad head values for {k}')
                require(k not in store, f'Duplicate measurement for {k}')
                store[k] = value
    for m in modes:
        for l in range(1, 7):
            for h in range(12):
                k = m, l, h
                reduced = rotates_16(m, l)
                require(k in data.heads and all((*k, i) in data.rope for i in range(8 if reduced else 16))
                        and all((*k, i) in data.dims for i in (D16 + D96 if reduced else D96)),
                        f'Missing frequency, dimension, or head for {k}')
                hd = data.heads[k]
                nsum = math.fsum(data.dims[*k, j] for j in D96)
                free = math.fsum(data.dims[*k, j] for j in D16) if reduced else 0
                slope = hd['slope']
                require(slope >= 0 and ((m == A and l != 4) or slope == 0)
                        and close(hd['nope_sum'], nsum + (free if m == N else 0))
                        and close(hd['alibi_qk_sum'], free if m == A else 0)
                        and close(hd['mean_bias'], -slope * hd['mean_distance'])
                        and close(hd['bias_512'], -slope * 512)
                        and close(hd['alibi_logit'], hd['mean_bias'] + hd['alibi_qk_sum'] / math.sqrt(128)),
                        f'Inconsistent unrotated sums / bias at {k}')
                require(close(data.heads[modes[0], l, h]['mean_distance'], hd['mean_distance']),
                        f'Sample distances differ across models at {k}')
    return data


def load_pair(folder, modes, pair_id, summaries):
    import numpy as np
    data = Data({}, {}, {}, {}, pair_id)
    distance = None
    for m in modes:
        with np.load(folder / m / 'fixed.npz', allow_pickle=False) as arr:
            ids = arr['pair_id'].astype(str).tolist()
            require(ids.count(pair_id) == 1, f'Missing / duplicated {pair_id} in {m}')
            p = ids.index(pair_id)
            d = float(arr['distance'][p])
            require(0 <= d <= 512 and (distance is None or distance == d), 'Inconsistent pair distances')
            distance = d
            C, a, qk, bias = (arr[key][p] for key in ('C', 'a', 'qk', 'bias'))
            for l in range(1, 7):
                for h in range(12):
                    k = m, l, h
                    reduced = rotates_16(m, l)
                    for i in range(8 if reduced else 16):
                        theta = summaries.rope[*k, i][0]
                        amp, peak = float(C[l-1, h, i]), float(a[l-1, h, i])
                        require(math.isfinite(amp) and amp >= 0 and (amp == 0 or
                                0 < peak <= math.tau / theta * 1.000002), f'Bad pair amplitude for {k}')
                        data.rope[*k, i] = theta, amp, (None if amp == 0 else peak), None
                    for j in (D16 + D96 if reduced else D96):
                        v = float(qk[l-1, h, j])
                        require(math.isfinite(v), f'Missing product at {k} {j}')
                        data.dims[*k, j] = v
                    s = summaries.heads[k]['slope']
                    b = float(bias[l-1, h])
                    require(close(b, -s * d), f'Bad ALiBi bias for {k}')
                    data.heads[k] = dict(slope=s, mean_distance=d, mean_bias=b, bias_512=-512 * s,
                                         alibi_logit=float(arr['alibi_logit'][p, l-1, h]))
    return data


@lru_cache(maxsize=64)
def font(face, size):
    name, index = {'cn': ('Hiragino Sans GB.ttc', 0), 'bold': ('Hiragino Sans GB.ttc', 2),
                   'mono': ('Menlo.ttc', 0), 'strong': ('Menlo.ttc', 1),
                   'title': ('Avenir Next.ttc', 0)}[face]
    return ImageFont.truetype('/System/Library/Fonts/' + name, size, index=index)


def fmt(x, digits=6, limit=12):
    if x is None:
        return 'NA'
    if not x:
        return '0'
    places = max(0, digits - 1 - math.floor(math.log10(abs(x))))
    s = f'{x:.{places}f}'
    return s if len(s) <= limit else f'{x:.{digits-1}e}'


def tint(value, scale):
    if not scale:
        return PAPER
    rgb = GAIN if value > 0 else LOSS
    amount = math.sqrt(abs(value) / scale)
    return tuple(round(255 - amount * (255 - x)) for x in rgb)


def render(data, modes, layer, output):
    local = layer != 4
    reduced = rotates_16(modes[0], layer)
    freq = 8 if reduced else 16
    pair = bool(data.pair_id)
    # Each row is one GQA group. Each head is a directly paired comparison.
    pad, gap, idx, col = 58, 36, 74, 192
    group_width = idx + col * len(modes)
    panel = 4 * group_width
    W = 2 * pad + 3 * panel + 2 * gap
    row, name, rh, sh, dh = 39, 62, 48, 49, 41
    extra = (sh + dh + 4 * row + 12) if reduced else 0
    bias_h = 105 if local and A in modes else 0
    above, below = 392, 152
    ph = name + rh + freq * row + 12 + extra + sh + dh + 24 * row + bias_h
    H = above + ph * 4 + gap * 3 + below
    page = Image.new('RGB', (W, H), PAPER)
    draw = ImageDraw.Draw(page)
    right = W - pad
    cmax = max(v[1] for v in data.rope.values())
    vmax = max(map(abs, data.dims.values()))

    def box(x, y, w, height, color):
        if w > 0 and height > 0:
            draw.rectangle((x, y, x + w - 1, y + height - 1), fill=color)

    def text(x, y, s, face='cn', size=29, color=INK, align='l', width=None):
        f = font(face, size)
        length = math.ceil(f.getlength(s))
        while width is not None and length > width and size > 20:
            size -= 1
            f = font(face, size)
            length = math.ceil(f.getlength(s))
        if width is not None and length > width:
            raise ValueError(f'Cell too narrow for {s!r}')
        x -= length if align == 'r' else length//2 if align == 'c' else 0
        glyph = '国' if face in ('cn', 'bold') else '0'
        _, a, _, b = f.getbbox(glyph)
        draw.text((x, y - (a + b)//2), s, font=f, fill=color)
        return x + length

    # Page heading and the key for the two model runs.
    for t, mode in enumerate(modes):
        w = (W - 2*pad)//len(modes)
        box(pad + w*t, 29, w, 9, COLOR[mode])
    headline = f'第 {layer} 层   ' + ('局部注意力' if local else '全局注意力') + '   /   逐头分解'
    text(pad, 92, '0.1B     /     ' + (f'固定位置对   {data.pair_id}' if pair else '验证集可见位置对汇总'),
         'bold', 35, COLOR[modes[0]])
    text(pad, 170, headline, 'bold', 66, width=panel-18)
    xm = pad + panel + gap
    text(xm, 94, '同一文段内，最多向前 512 个位置并包含自身' if local else
         '同一文段内，当前位置及之前的所有位置', 'cn', 34, SUB, width=panel-18)
    count = (f"相对距离   {data.heads[modes[0], layer, 0]['mean_distance']:.0f} token" if pair else
             f'每个查询头统计   {data.pairs[layer]:,}   对')
    text(xm, 169, count, 'bold', 48, width=panel-18)
    xr = xm + panel + gap
    for t, m in enumerate(modes):
        y = (98 + 72*t) if len(modes) == 2 else 134
        box(xr, y-27, 65, 54, COLOR[m])
        text(xr+32, y, KEY[m], 'strong', 34, PAPER, 'c')
        title = {N: 'NoPE 组', A: 'ALiBi 组', P: '配套 Partial', B: '原始 Partial'}[m]
        if reduced:
            title += ('    /    RoPE 16 + NoPE 112' if m == N else
                      '    /    RoPE 16 + NoPE 96 + ALiBi 16')
        else:
            title += '    /    RoPE 32 + NoPE 96'
        text(xr+89, y, title, 'bold', 38, COLOR[m], width=panel-98)
    box(pad, 235, right-pad, 125, LIGHT)
    text(pad+21, 271, 'θᵢ = 100000^(−i/16)     (i, i+16)', 'strong', 34, width=panel-50)
    text(pad+21, 323, '角频率单位为弧度 / token。维度和头编号从 0 开始。', 'cn', 29, SUB, width=panel-50)
    text(xm+21, 271, 'C 为振幅，a 为最小严格正峰位，单位为 token。' if pair else
         'C 和 a 由平均正余弦系数合成。ρ 表示相位一致性。', 'bold', 31, width=panel-50)
    text(xm+21, 323, '振幅条长度正比于振幅的平方根。零振幅时峰位记为 NA。' if pair else
         'a 为最小严格正峰位（token）。振幅条长度正比于振幅的平方根。', 'cn', 29, SUB, width=panel-50)
    text(xr+21, 271, 'j 列标明未旋转维度，表中为该维的 q × k。' if pair else
         'j 列标明未旋转维度，表中为该维 q × k 的均值。', 'bold', 31, width=panel-50)
    box(xr+22, 306, 44, 31, GAIN)
    box(xr+180, 306, 44, 31, LOSS)
    text(xr+76, 323, '正值', 'cn', 29, SUB)
    text(xr+234, 323, '负值', 'cn', 29, SUB)
    text(xr+355, 323, '底色深度正比于数值绝对值的平方根。', 'cn', 29, SUB, width=panel-375)

    def rope_table(x, y, h):
        box(x, y, panel, name, INK)
        text(x+18, y+name//2, f'Q {h:02d}    /    KV {h//3}', 'title', 37, PAPER)
        text(x+panel-19, y+name//2, f'RoPE    /    {freq} 个频率', 'bold', 31, PAPER, 'r')
        y += name
        base = 330
        mw = (panel-base)//len(modes)
        metrics = ('Cᵢ', 'aᵢ') if pair else ('Cᵢ', 'aᵢ', 'ρᵢ')
        edges = [73, base]
        labels = [('i',SUB), ('θᵢ',SUB)]
        box(x, y, base, rh, LIGHT)
        for t,m in enumerate(modes):
            p = base + mw*t
            box(x+p, y, mw, rh, PALE[m])
            for u,metric in enumerate(metrics):
                edges.append(p+mw*(u+1)//len(metrics))
                labels.append((KEY[m]+' · '+metric,COLOR[m]))
        for edge,(s,colr) in zip(edges,labels):
            text(x+edge-16, y+rh//2, s, 'strong', 29, colr, 'r')
        y += rh
        for i in range(freq):
            yy = y + row*i
            if i%2:
                box(x, yy, panel, row, CLOUD)
            if i == 7:
                box(x, yy, 7, row, '#bd541e')
            if i%4 == 0:
                box(x, yy, panel, 1, RULE)
            text(x+edges[0]-16, yy+row//2, str(i), 'mono', 27, SUB, 'r')
            text(x+edges[1]-16, yy+row//2, fmt(data.rope[modes[0],layer,h,i][0]), 'mono', 27, SUB, 'r')
            for t,m in enumerate(modes):
                _,c,a,rho = data.rope[m,layer,h,i]
                first = 2 + t*len(metrics)
                l, r = edges[first-1], edges[first]
                if cmax > 0:
                    box(x+l+4, yy+3, round((r-l-8)*math.sqrt(c/cmax)), row-6, BARS[m])
                box(x+l, yy, 1, row, RULE)
                for u,val in enumerate((c,a) if pair else (c,a,rho)):
                    pos = first+u
                    text(x+edges[pos]-16, yy+row//2, fmt(val, 5 if u==2 else 6), 'mono', 27,
                         INK if u<2 else SUB, 'r', edges[pos]-edges[pos-1]-25)
        y += freq*row
        box(x, y, panel, 2, RULE)
        return y+12

    def component_table(x, y, h, dims):
        freed = dims == D16
        n = len(dims)//4
        box(x, y, panel, sh, '#e6eef3')
        if freed:
            title = '释放的 16 维   /   ' + '    '.join(('N 归入 NoPE' if m == N else 'A 用于 ALiBi') for m in modes)
        else:
            title = 'NoPE    /    原有 96 维'
        text(x+13, y+sh//2, title, 'bold', 28, INK, width=panel//2+25)
        for t,m in enumerate(modes):
            val = math.fsum(data.dims[m,layer,h,j] for j in dims)
            edge = x + panel - 16 - (len(modes)-1-t)*410
            text(edge, y+sh//2, f'{KEY[m]}  ∑ = {fmt(val)}', 'strong', 27, COLOR[m], 'r', 393)
        y += sh
        for block in range(4):
            bx = x + block*group_width
            box(bx, y, idx, dh, LIGHT)
            text(bx+idx-12, y+dh//2, 'j', 'strong', 26, SUB, 'r')
            for t,m in enumerate(modes):
                start=bx+idx+col*t
                box(start,y,col,dh,PALE[m])
                label = KEY[m]+('  q·k' if pair else '  E[q×k]')
                text(start+col-10, y+dh//2, label, 'strong', 25, COLOR[m], 'r', col-18)
            for r in range(n):
                j = dims[block*n+r]
                yy = y+dh+row*r
                box(bx, yy, idx, row, LIGHT if r%2==0 else CLOUD)
                text(bx+idx-12, yy+row//2, str(j), 'mono', 26, SUB, 'r')
                for t,m in enumerate(modes):
                    v = data.dims[m,layer,h,j]
                    start = bx+idx+col*t
                    box(start, yy+1, col-1, row-1, tint(v,vmax))
                    text(start+col-10, yy+row//2, fmt(v, 5, 11), 'mono', 26,
                         INK, 'r', col-17)
                if r%4 == 0:
                    box(bx, yy, group_width, 1, RULE)
            if block:
                box(bx, y, 2, dh+row*n, RULE)
        y += dh+row*n
        box(x,y,panel,2,RULE)
        return y

    def bias_table(x, y, h):
        v = data.heads[A,layer,h]
        columns = [('A · 斜率','slope'), ('距离' if pair else '平均距离','mean_distance'),
                   ('偏置' if pair else '平均偏置','mean_bias'),
                   ('偏置 (512)','bias_512'), ('16 维项 + 偏置','alibi_logit')]
        y += 9
        for t,(label,field) in enumerate(columns):
            start = x + panel*t//len(columns)
            w = x + panel*(t+1)//len(columns) - start
            box(start,y,w-1,bias_h-9,PALE[A])
            text(start+w//2, y+24, label, 'bold', 26, COLOR[A], 'c', w-16)
            text(start+w//2, y+67, fmt(v[field]), 'strong', 27, INK, 'c', w-16)
        return y + bias_h-9

    for h in range(12):
        x = pad + (h%3)*(panel+gap)
        y = above + (h//3)*(ph+gap)
        cy = rope_table(x,y,h)
        if reduced:
            cy = component_table(x,cy,h,D16)+12
        cy = component_table(x,cy,h,D96)
        if bias_h:
            cy = bias_table(x,cy,h)
        require(cy == y+ph, 'Panel grid height mismatch')
    y = H - below
    footer = ('ALiBi 每头加一次偏置，偏置等于负斜率乘以距离。最后一列为释放的 16 维内积除以 √128 后再加偏置。' if bias_h else
              'RoPE 旋转 32 维，剩余 96 维不旋转，偏置为零。' if not reduced else
              '释放的 16 维与原有 96 维均不旋转，合计 112 维，偏置为零。')
    text(pad,y+50,footer,'bold',30,INK,width=right-pad-680)
    text(pad,y+102,'未旋转逐维乘积及各组之和均未缩放。橙色标记为 i = 7。各图色阶在本次选择的模型与样本的六层间保持一致。',
         'cn',29,SUB,width=right-pad-680)
    text(right,y+50,'C max   '+fmt(cmax),'strong',29,INK,'r')
    text(right,y+102,('|q×k| max   ' if pair else '|E[q×k]| max   ')+fmt(vmax),'mono',28,SUB,'r')
    page.save(output, format='PNG', compress_level=5, dpi=(220,220))
    page.close()
    print(f'{output}   {W} x {H}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', '--input', type=Path, default=ROOT/'data')
    ap.add_argument('--output', type=Path)
    ap.add_argument('--models', nargs='+', choices=(*MODES, *CONTROLS), default=MODES)
    ap.add_argument('--layer', type=int, choices=range(1,7))
    ap.add_argument('--pair', help='Select a fixed token occurrence, e.g. P001')
    args = ap.parse_args()
    modes = tuple(m for m in (*MODES, *CONTROLS) if m in args.models)
    if len(modes) > 1 and any(m in CONTROLS for m in modes):
        ap.error('Use --models partial or --models baseline separately from the two SWA16 runs.')
    data = load_summary(args.data, modes)
    if args.pair:
        data = load_pair(args.data, modes, args.pair, data)
    out = args.output or ROOT/'figures'
    if args.output is None:
        if len(modes) == 1:
            out = out/modes[0]
        if args.pair:
            out = out/args.pair
    out.mkdir(parents=True,exist_ok=True)
    for l in ([args.layer] if args.layer else range(1,7)):
        render(data,modes,l,out/f'layer_{l}.png')


if __name__ == '__main__':
    main()
