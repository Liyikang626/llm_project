"""Draw six head-by-head comparisons from frequencies.csv, dims.csv and heads.csv.

Run python3 render.py on macOS. Optional --root DIR and --layer N.
"""
from __future__ import annotations

import argparse
import csv
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
MODELS = ("baseline", "partial47172", "drop78")
NAMES = ("原始 baseline", "配套 Partial 47172", "drop78")
KEYS = ("B", "P", "D")
COLORS = ("#2c5992", "#76469a", "#00695f")
PALE = ("#e6effb", "#f1ebfa", "#ddf4ed")
BARS = ("#abc8ea", "#d7bfef", "#94d6c4")
INK, SUB, GRID, FOG = "#172f43", "#41596c", "#c9d7e0", "#eef3f7"
AMBER, GOLD = "#914a08", "#fff0d5"
PLUS, MINUS = (126, 196, 230), (246, 158, 111)
RELEASED = (7, 23, 8, 24)
OLD = tuple(range(32, 128))


def check(valid, detail):
    if not valid:
        raise ValueError(str(detail))


def optional(value):
    return None if value.strip().lower() in ("", "na", "nan", "none") else float(value)


def load(root):
    freq, dims, heads, counts = {}, {}, {}, {}
    for name, table in (("frequencies", freq), ("dims", dims), ("heads", heads)):
        with (root / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                m = MODELS.index(r["model"])
                layer, h, kv, n = (int(r[k]) for k in ("layer", "head", "kv_head", "n_pairs"))
                key = m, layer, h
                check(1 <= layer <= 6 and 0 <= h < 12 and kv == h//3 and n > 0
                      and counts.setdefault(layer, n) == n, (name, key))
                reduced = m == 2 and layer != 4
                if table is freq:
                    i = int(r["i"])
                    key += (i,)
                    theta, c = float(r["theta"]), float(r["C"])
                    a, rho = optional(r["a"]), optional(r["rho"])
                    check(i in range(16) and not (reduced and i in (7, 8))
                          and math.isclose(theta, 100000**(-i/16), rel_tol=2e-6)
                          and 0 <= c < math.inf and (a is None) == (c == 0)
                          and (a is None or 0 < a <= math.tau/theta*1.000002)
                          and (c == 0 if rho is None else 0 <= rho <= 1.000002), key)
                    value = theta, c, a, rho
                elif table is dims:
                    j = int(r["j"])
                    key += (j,)
                    value = float(r["mean_qk"])
                    check(math.isfinite(value) and ((j in OLD and r["group"] == "nope")
                          or (reduced and j in RELEASED and r["group"] == "released")), key)
                else:
                    value = tuple(float(r[k]) for k in ("original_nope_sum", "released_sum", "nope_sum"))
                check(key not in table, ("duplicate", name, key))
                table[key] = value
    peaks = {}
    for m in range(3):
        for layer in range(1, 7):
            for h in range(12):
                key = m, layer, h
                reduced = m == 2 and layer != 4
                indices = [i for i in range(16) if not (reduced and i in (7, 8))]
                peaks[key] = max(indices, key=lambda i: freq[key+(i,)][1])
                fixed = math.fsum(dims[key+(j,)] for j in OLD)
                extra = math.fsum(dims[key+(j,)] for j in RELEASED) if reduced else 0
                for a, b in zip(heads[key], (fixed, extra, fixed+extra)):
                    check(math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-7), ("NoPE sum", key, a, b))
    return freq, dims, heads, counts, peaks


@lru_cache(maxsize=96)
def font(kind, size):
    file, index = {"cn": ("Hiragino Sans GB.ttc", 0), "title": ("Hiragino Sans GB.ttc", 2),
                   "mono": ("Menlo.ttc", 0), "bold": ("Menlo.ttc", 1)}[kind]
    return ImageFont.truetype("/System/Library/Fonts/" + file, size, index=index)


def fmt(v, digits=6, width=11):
    if v is None:
        return "NA"
    if v == 0:
        return "0"
    p = max(0, digits-1-math.floor(math.log10(abs(v))))
    text = f"{v:.{p}f}"
    return text if len(text) <= width else f"{v:.{digits-1}e}"


def render(data, layer, dest):
    freq, dims, heads, counts, peaks = data
    local = layer != 4
    cmax = max(v[1] for v in freq.values()) or 1.
    dmax = max(map(abs, dims.values())) or 1.
    pad, gap, panel = 54, 40, 2124
    header, footer, row = 390, 143, 39
    title_h, cols_h, extra_h, sums_h = 65, 47, 71 if local else 0, 63
    panel_h = title_h + cols_h + 16*row + extra_h + sums_h + cols_h + 24*row + sums_h
    width = 2*pad + 3*panel + 2*gap
    height = header + 4*panel_h + 3*gap + footer
    page = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(page)

    def box(x, y, w, h, color):
        if w > 0 and h > 0:
            draw.rectangle((x, y, x+w-1, y+h-1), fill=color)

    def label(x, y, text, kind="cn", size=28, color=INK, align="l", limit=None):
        face = font(kind, size)
        while limit and face.getlength(text) > limit and size > 19:
            size -= 1
            face = font(kind, size)
        w = math.ceil(face.getlength(text))
        left = x - {"l": 0, "r": w, "c": w//2}[align]
        check(left >= 0 and left+w <= width and (limit is None or w <= limit), ("text", text))
        # Keep numbers and labels on the same baseline even if they contain subscripts.
        _, top, _, bot = face.getbbox("0" if kind in ("mono", "bold") else "国")
        draw.text((left, y-(top+bot)//2), text, font=face, fill=color)

    def tint(v):
        return tuple(round(255 - (255-c)*math.sqrt(abs(v)/dmax)) for c in (PLUS if v >= 0 else MINUS))

    x0, x1, x2 = [pad + n*(panel+gap) for n in range(3)]
    box(pad, 22, width-2*pad, 9, COLORS[2])
    label(x0, 86, "0.1B   /   Partial RoPE   /   验证集逐头分解", "title", 37, COLORS[2])
    label(x0, 167, f"第 {layer} 层    " + ("局部注意力   SWA" if local else "全局注意力   Global"),
          "title", 67)
    label(x1, 87, "同一文段内，含当前位置及此前最多 512 个位置" if local else
          "同一文段内，含当前位置及之前的所有位置", "cn", 36, SUB)
    label(x1, 166, f"每个查询头   /   {counts[layer]:,} 个可见位置对", "title", 49)
    for m in range(3):
        y = 65 + m*58
        box(x2, y-23, 58, 46, COLORS[m])
        label(x2+29, y, KEYS[m], "bold", 32, "white", "c")
        label(x2+83, y, NAMES[m], "title", 34, COLORS[m])
        dims_txt = "28 维 RoPE  +  100 维 NoPE" if local and m == 2 else "32 维 RoPE  +  96 维 NoPE"
        label(x2+600, y, dims_txt, "title", 33, COLORS[m])
        if m == 2:
            label(x2+1300, y, "i = 7, 8 的四维转入 NoPE" if local else "本层保留全部 16 对", "title", 32, AMBER if local else COLORS[2])
    box(pad, 232, width-2*pad, 126, FOG)
    label(x0+23, 267, "θᵢ = 100000^(−i/16)      (i, i+16)", "bold", 34)
    label(x0+23, 319, "角频率单位为弧度 / token。维度、频率与头均从 0 编号。", "cn", 30, SUB)
    label(x1+23, 267, "C 为合成振幅，a 为最小严格正峰位（token），ρ 为相位一致性。", "title", 31)
    label(x1+23, 319, "每组最大振幅加粗，条长正比于振幅的平方根。零振幅的峰位记为 NA。", "cn", 29, SUB)
    label(x2+23, 267, "未旋转维度 j 显示该维 q × k 的均值。逐维相加时保留正负号。", "title", 31)
    for n, (color, text) in enumerate(((PLUS, "正值"), (MINUS, "负值"))):
        box(x2+23+170*n, 302, 50, 31, color)
        label(x2+87+170*n, 319, text, "cn", 29, SUB)
    label(x2+370, 319, "颜色越深，均值的绝对值越大。数值均未除以 √128。", "cn", 29, SUB)

    def rope_table(x, y, h):
        base, mw = 324, 600
        box(x, y, base, title_h, INK)
        label(x+20, y+title_h//2, f"Q{h:02}  /  KV{h//3}", "bold", 34, "white")
        box(x, y+title_h, base, cols_h, FOG)
        for dx, txt in ((64, "i"), (base-14, "θᵢ")):
            label(x+dx, y+title_h+cols_h//2, txt, "bold", 27, SUB, "r")
        fields = [(212, "Cᵢ"), (431, "aᵢ"), (600, "ρᵢ")]
        for m in range(3):
            start = x+base+mw*m
            box(start, y, mw, title_h, COLORS[m])
            label(start+17, y+title_h//2, f"{KEYS[m]}   {NAMES[m]}", "title", 30, "white", limit=345)
            label(start+mw-18, y+title_h//2, f"最大 C 在 i = {peaks[m,layer,h]}", "title", 26, "white", "r", 212)
            box(start, y+title_h, mw, cols_h, PALE[m])
            for end, metric in fields:
                label(start+end-16, y+title_h+cols_h//2, metric, "bold", 29, COLORS[m], "r")
        y += title_h+cols_h
        for i in range(16):
            yy = y + i*row
            mid = yy + row//2
            released = local and i in (7, 8)
            if i % 2:
                box(x, yy, panel, row, "#f6f9fb")
            if released:
                box(x, yy, base, row, GOLD)
                box(x, yy, 7, row, AMBER)
            if i % 4 == 0:
                box(x, yy, panel, 1, GRID)
            label(x+64, mid, str(i), "bold" if released else "mono", 27, AMBER if released else SUB, "r")
            label(x+base-14, mid, fmt(freq[0,layer,h,i][0], 7, 13), "mono", 27, SUB, "r", 232)
            for m in range(3):
                left = x+base+m*mw
                if m == 2 and released:
                    box(left, yy, mw, row, GOLD)
                    label(left+mw//2, mid, f"转入 NoPE       j = {i}, {i+16}", "title", 27, AMBER, "c")
                    continue
                _, c, a, rho = freq[m,layer,h,i]
                box(left, yy, 1, row, GRID)
                box(left+4, yy+3, round(204*math.sqrt(c/cmax)), row-6, BARS[m])
                peak = peaks[m,layer,h] == i
                for k, (end, _) in enumerate(fields):
                    label(left+end-16, mid, fmt((c, a, rho)[k], 5 if k == 2 else 6),
                          "bold" if k == 0 and peak else "mono", 27,
                          COLORS[m] if k == 0 and peak else SUB if k == 2 else INK,
                          "r", end-(fields[k-1][0] if k else 0)-23)
        return y+16*row

    def nope_table(x, y, h):
        if local:
            box(x, y+6, panel, extra_h-10, GOLD)
            label(x+16, y+extra_h//2, "D 新增 4 维", "title", 30, AMBER)
            for n, j in enumerate(RELEASED):
                v = dims[2,layer,h,j]
                start = x+231+354*n
                label(start, y+extra_h//2, f"j={j}", "bold", 27, AMBER)
                box(start+87, y+11, 212, extra_h-20, tint(v))
                label(start+287, y+extra_h//2, fmt(v), "bold", 28, INK, "r", 193)
            label(x+panel-17, y+extra_h//2, "4 维合计   "+fmt(heads[2,layer,h][1]), "title", 30, AMBER, "r", 434)
            y += extra_h
        for total in (False, True):
            box(x, y+1, panel, sums_h-2, INK if total else FOG)
            label(x+17, y+sums_h//2, "NoPE 合计" if total else "原有 96 维   /   j = 32–127",
                  "title", 30, "white" if total else INK)
            for m in range(3):
                n = 100 if local and total and m == 2 else 96
                val = heads[m,layer,h][2 if total else 0]
                text = f"{KEYS[m]}   {n} 维    {fmt(val, 7, 12)}"
                label(x+panel-18-(2-m)*546, y+sums_h//2, text, "title", 29,
                      PALE[m] if total else COLORS[m], "r", 520)
            y += sums_h
            if total:
                break
            for group in range(4):
                left = x+group*531
                box(left, y, 69, cols_h+24*row, FOG)
                label(left+56, y+cols_h//2, "j", "bold", 27, SUB, "r")
                for m in range(3):
                    start = left+69+154*m
                    box(start, y, 154, cols_h, PALE[m])
                    label(start+77, y+cols_h//2, KEYS[m]+" E[q×k]", "bold", 25, COLORS[m], "c", 145)
                for r in range(24):
                    j = 32+group*24+r
                    yy = y+cols_h+row*r
                    label(left+58, yy+row//2, str(j), "mono", 25, SUB, "r")
                    for m in range(3):
                        v = dims[m,layer,h,j]
                        start = left+69+154*m
                        box(start, yy+1, 153, row-1, tint(v))
                        label(start+145, yy+row//2, fmt(v, 5, 10), "mono", 25, INK, "r", 140)
                    if r % 4 == 0:
                        box(left, yy, 531, 1, GRID)
                if group:
                    box(left, y, 2, cols_h+24*row, GRID)
            y += cols_h+24*row
        return y

    for h in range(12):
        x = pad + (h % 3)*(panel+gap)
        y = header + (h//3)*(panel_h+gap)
        end = nope_table(x, rope_table(x, y, h), h)
        check(end == y+panel_h, ("layout", h))
    y = height-footer
    note = ("D 的 NoPE 合计为原 96 维与新增 4 维之和。i = 7、8 的 θ 仅适用于两个对照模型，其余频率保持原编号。"
            if local else "第 4 层的三组模型均保留全部 16 对旋转维度，NoPE 合计为原有 96 维之和。")
    label(pad, y+47, note, "title", 32)
    label(pad, y+100, "每行三头共享同一 KV 头。C 和 a 由平均余弦与正弦系数合成。振幅条与逐维乘积色阶在六层、三组模型之间统一。", "cn", 30, SUB)
    label(width-pad, y+47, "max C = "+fmt(cmax), "bold", 28, INK, "r")
    label(width-pad, y+100, "max |E[q×k]| = "+fmt(dmax), "mono", 28, SUB, "r")
    page.save(dest, format="PNG", compress_level=5, dpi=(220, 220))
    page.close()
    print(dest, width, height, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--layer", type=int, choices=range(1, 7))
    args = parser.parse_args()
    loaded = load(args.root)
    out = args.root / "figures"
    out.mkdir(exist_ok=True)
    for layer in [args.layer] if args.layer else range(1, 7):
        render(loaded, layer, out / f"layer_{layer}.png")
