"""Summarize headwise RoPE maxima for the Task 4 Partial RoPE checkpoint.

Run python3 -B overview.py, or provide --root pointing to an experiment
directory containing data/rope.csv. Only the Python standard library and
Pillow are needed. Fonts come from macOS.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import fmean, median

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
MODEL = "partial08"
LAYERS, HEADS, N_FREQ, GROUP = 20, 24, 16, 6
THETA = [100_000 ** (-i / 16) for i in range(N_FREQ)]
SCALE = 2
FONTS = {
    "body": ("Hiragino Sans GB.ttc", 0),
    "bold": ("Hiragino Sans GB.ttc", 2),
    "digits": ("Menlo.ttc", 0),
    "strong": ("Menlo.ttc", 1),
    "latin": ("Avenir Next.ttc", 0),
}
INK, SUB, RULE = "#152e43", "#425d72", "#d8e2e9"
TEAL, VIOLET = "#00695f", "#554690"
# The midpoint highlights one specific index, not the magnitude of C.
COLORS = (
    "#eaf1f8", "#e3edf5", "#dce9f2", "#d4e5ef",
    "#cde6eb", "#c0e3e5", "#afdedc", TEAL,
    "#fff1cf", "#ffeac2", "#ffe3b5", "#ffdaad",
    "#ffd1a9", "#fac5a2", "#f8b99d", "#f2ad99",
)


def kind(layer):
    return "Global" if layer % 4 == 0 else "SWA"


def load(path):
    """Validate all 7,680 rows and index independent of CSV ordering."""
    table = {}
    counts = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for line, row in enumerate(csv.DictReader(f), 2):
            l, h, i = (int(row[k]) for k in ("layer", "head", "i"))
            key = (l, h, i)
            if (not (1 <= l <= LAYERS and 0 <= h < HEADS and 0 <= i < N_FREQ)
                    or row["model"] != MODEL or int(row["kv_head"]) != h // GROUP
                    or key in table):
                raise ValueError(f"Invalid or repeated head/frequency at line {line}: {key}")
            n = int(row["n_pairs"])
            if n <= 0 or counts.setdefault(kind(l), n) != n:
                raise ValueError(f"Unexpected number of visible pairs, line {line}")
            if not math.isclose(float(row["theta"]), THETA[i], rel_tol=2e-7):
                raise ValueError(f"Unexpected angular frequency at {key}")
            c = float(row["C"])
            if (not math.isfinite(c) or c < 0 or
                    not math.isclose(c, math.hypot(float(row["A"]), float(row["B"])),
                                     rel_tol=1e-10, abs_tol=1e-12)):
                raise ValueError(f"C does not match the norm of mean coefficients at {key}")
            table[key] = row
    if len(table) != LAYERS * HEADS * N_FREQ:
        raise ValueError(f"Expected {LAYERS*HEADS*N_FREQ} frequency records, found {len(table)}")
    return table


def summarize(table):
    peaks, layers = [], []
    for l in range(1, LAYERS + 1):
        counts = Counter()
        amplitudes = defaultdict(list)
        n = int(table[l, 0, 0]["n_pairs"])
        common = dict(model=MODEL, layer=l, attention=kind(l))
        for h in range(HEADS):
            rows = [table[l, h, i] for i in range(N_FREQ)]
            c = [float(r["C"]) for r in rows]
            for i, val in enumerate(c):
                amplitudes[i].append(val)
            # Use the original precision. Break exact ties by lower frequency index.
            order = sorted(range(N_FREQ), key=c.__getitem__, reverse=True)
            i = order[0]
            counts[i] += 1
            peaks.append(dict(
                **common, head=h, kv_head=h // GROUP, n_pairs=n,
                peak_i=i, peak_theta=rows[i]["theta"], peak_C=c[i],
                peak_a=rows[i]["a"], peak_rho=rows[i]["rho"],
                C7=c[7], a7=rows[7]["a"], rho7=rows[7]["rho"],
                C7_rank=order.index(7) + 1, C7_is_peak=int(i == 7),
                runner_up_i=order[1], runner_up_C=c[order[1]],
            ))
        totals = [math.fsum(amplitudes[i]) for i in range(N_FREQ)]
        total = math.fsum(totals)
        layers.append(dict(
            **common, n_heads=HEADS, n_pairs_per_head=n,
            heads_peak_7=counts[7], peak_7_rate=counts[7] / HEADS,
            mean_C7=fmean(amplitudes[7]), median_C7=median(amplitudes[7]),
            heads_peak_0_7=sum(counts[i] for i in range(8)),
            share_C_0_7=math.fsum(totals[:8]) / total if total else "NA",
            peak_i_sum_over_heads=max(range(N_FREQ), key=totals.__getitem__),
            **{f"peak_count_{i}": counts[i] for i in range(N_FREQ)},
        ))
    return peaks, layers


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@lru_cache(maxsize=96)
def font(face, size):
    filename, index = FONTS[face]
    return ImageFont.truetype(str(Path("/System/Library/Fonts") / filename),
                              size * SCALE, index=index)


def render(path, peaks, layers):
    width, height = 1830, 1424
    img = Image.new("RGB", (width * SCALE, height * SCALE), "white")
    draw = ImageDraw.Draw(img)

    def rect(x, y, w, h, color):
        if w > 0 and h > 0:
            draw.rectangle((round(x*SCALE), round(y*SCALE),
                            round((x+w)*SCALE)-1, round((y+h)*SCALE)-1), fill=color)

    def text(x, y, value, face="body", size=20, color=INK, align="left", limit=None):
        value = str(value)
        f = font(face, size)
        while limit and f.getlength(value) > SCALE * limit and size > 14:
            size -= 1
            f = font(face, size)
        length = f.getlength(value)
        px = SCALE * x - {"left": 0, "right": length, "center": length/2}[align]
        _, top, _, bottom = f.getbbox(value)
        py = SCALE * y - (top+bottom)/2
        draw.text((round(px), round(py)), value, font=f, fill=color)

    def tile(x, y, w, h, i, size):
        rect(x, y, w, h, COLORS[i])
        text(x+w/2, y+h/2, i, "strong" if i == 7 else "digits", size,
             "white" if i == 7 else INK, "center")

    left, right = 40, width-40
    x0, pitch, group_gap = 190, 50, 12
    y0, row_pitch, layer_gap = 287, 47, 10
    rect(left, 18, right-left, 5, TEAL)
    text(left, 66, "0.8B Partial RoPE  ·  逐头最强频率", "bold", 39)
    text(left, 113, "每格标出本头内汇总振幅 C 最大的频率编号 i。深青色突出 i = 7。", size=22, color=SUB)
    for group, x, color, label in (("SWA", 1122, TEAL, "局部层"), ("Global", 1477, VIOLET, "全局层")):
        subset = [r for r in layers if r["attention"] == group]
        hits = sum(r["heads_peak_7"] for r in subset)
        n = sum(r["n_heads"] for r in subset)
        rect(x-22, 45, 2, 84, RULE)
        text(x, 58, f"{label}中 i = 7 最强的头", "bold", 20, color)
        text(x, 105, f"{hits} / {n}", "latin", 33, color)
        text(x+297, 105, f"{hits/n:.1%}", "strong", 24, color, "right")
    text(left, 173, "频率编号 i", "bold", 20)
    for i in range(N_FREQ):
        tile(x0+i*44, 155, 41, 36, i, 19)
    text(941, 173, "i 越大，角频率越低", size=19, color=SUB)
    text(right, 173, f"i = 7     ·     θ = {THETA[7]:.8f}     ·     周期 {math.tau/THETA[7]:.2f} token",
         "bold", 19, TEAL, "right")

    rect(left, 210, right-left, 69, "#ebf1f5")
    text(68, 245, "层", "bold", 19, align="center")
    text(139, 245, "注意力", "bold", 19, align="center")
    for kv in range(HEADS // GROUP):
        x = x0 + kv * (GROUP*pitch + group_gap)
        rect(x, 210, GROUP*pitch-2, 32, "#dae6ed")
        text(x+GROUP*pitch/2-1, 226, f"KV {kv}", "strong", 18, INK, "center")
        for offset in range(GROUP):
            text(x+offset*pitch+(pitch-2)/2, 261, f"H{kv*GROUP+offset}", "strong", 18, SUB, "center")
    text(1538, 231, "i = 7 最强", "bold", 19, TEAL, "center")
    text(1538, 261, "头数 / 24", size=17, color=SUB, align="center")
    text(1712, 231, "i = 7 的平均 C", "bold", 19, INK, "center")
    text(1712, 261, "全部 24 个头", size=17, color=SUB, align="center")

    for k, row in enumerate(layers):
        y = y0 + k*row_pitch + k//4*layer_gap
        mid = y+(row_pitch-3)/2
        global_layer = row["attention"] == "Global"
        if global_layer:
            rect(left, y-1, right-left, row_pitch-1, "#eeebfa")
            rect(left, y-1, 5, row_pitch-1, VIOLET)
        text(54, mid, f'L{row["layer"]:02d}', "strong", 20, VIOLET if global_layer else INK)
        text(135, mid, "全局" if global_layer else "局部", "bold" if global_layer else "body",
             19, VIOLET if global_layer else SUB, "center")
        for h in range(HEADS):
            x = x0 + pitch*h + h//GROUP*group_gap
            tile(x, y, pitch-2, row_pitch-3, peaks[k*HEADS+h]["peak_i"], 23)
        count = row["heads_peak_7"]
        rect(1450, mid-6, 88, 12, "#d9e4e9")
        rect(1450, mid-6, 88*count/HEADS, 12, TEAL)
        text(1624, mid, f"{count:2}/24", "strong", 21, TEAL if count else SUB, "right")
        text(1767, mid, f'{row["mean_C7"]:.3f}', "digits", 21, INK, "right", 121)

    rect(left, 1282, right-left, 2, RULE)
    local_count = layers[0]["n_pairs_per_head"]
    global_count = layers[3]["n_pairs_per_head"]
    text(left, 1315, f"局部层最大回看距离为 512，每头统计 {local_count:,} 对。第 4、8、12、16、20 层使用全局注意力，每头统计 {global_count:,} 对。",
         size=20, color=SUB)
    text(left, 1354, "先在各头、各频率内对所有可见位置对的余弦和正弦系数分别取均值，再求这两个均值组成的向量的模长 C。",
         size=20, color=SUB)
    text(left, 1393, "最右列固定 i = 7，对本层 24 个头的 C 取算术平均。频率排名使用未舍入的 C，并列时取编号较小者。",
         size=20, color=SUB)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    data = args.root / "data"
    peaks, layers = summarize(load(data / "rope.csv"))
    render(args.root / "figures" / "overview.png", peaks, layers)
    write(data / "peaks.csv", peaks)
    write(data / "layers.csv", layers)
    for group in ("SWA", "Global"):
        selected = [p for p in peaks if p["attention"] == group]
        hits = sum(row["C7_is_peak"] for row in selected)
        print(f"{group} max C at i=7: {hits}/{len(selected)} = {hits/len(selected):.2%}")


if __name__ == "__main__":
    main()
