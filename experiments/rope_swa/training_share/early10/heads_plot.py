"""Render the 45 replay checkpoints in heads.csv as a per-head NoPE heatmap."""
from __future__ import annotations

import argparse
import csv
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
STEPS = sorted(set(range(0, 401, 10)) | {1, 5, 25, 382})
LAYERS = range(1, 7)
HEADS = range(12)
SCALE = 2
INK, SUB, TEAL = "#152e43", "#425d72", "#00695f"
FONTS = {
    "body": ("Hiragino Sans GB.ttc", 0), "title": ("Hiragino Sans GB.ttc", 2),
    "digit": ("Menlo.ttc", 0), "bold": ("Menlo.ttc", 1),
}
# The neutral middle corresponds to equal absolute contributions.
RAMP = [
    (25, 59, 109), (55, 114, 167), (124, 177, 211), (190, 221, 237),
    (249, 249, 245),
    (251, 220, 176), (239, 161, 91), (191, 89, 43), (126, 41, 27),
]


def read_replay(path: Path):
    shares = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["run"] != "replay":
                continue
            layer, head, step = (int(row[k]) for k in ("layer", "head", "step"))
            if step not in STEPS:
                continue
            key = layer, head, step
            p = float(row["nope_share"])
            if layer not in LAYERS or head not in HEADS or key in shares or not 0 <= p <= 1:
                raise ValueError(f"Invalid or duplicate replay reading {key}: {p}")
            shares[key] = p
    expected = {(l, h, t) for l in LAYERS for h in HEADS for t in STEPS}
    missing = expected - shares.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} replay readings beginning with {min(missing)}")
    return shares


@lru_cache(maxsize=32)
def font(kind, size):
    name, index = FONTS[kind]
    return ImageFont.truetype(str(Path("/System/Library/Fonts") / name), size * SCALE, index=index)


def shade(p):
    pos = p * (len(RAMP) - 1)
    i = min(int(pos), len(RAMP) - 2)
    return tuple(round(a + (b - a) * (pos - i)) for a, b in zip(RAMP[i], RAMP[i + 1]))


def ink_for(rgb):
    # Switch between dark and white labels according to the cell luminance.
    def linear(c):
        x = c / 255
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
    lum = sum(linear(c) * w for c, w in zip(rgb, (0.2126, 0.7152, 0.0722)))
    return "#ffffff" if lum < 0.18 else "#060e16"


def render(root: Path):
    shares = read_replay(root / "heads.csv")
    margin, layer_w, head_w, cw, rh = 34, 88, 56, 44, 27
    top, header_h, gap = 166, 32, 13
    left = margin + layer_w + head_w
    right = left + cw * len(STEPS)
    block_h = header_h + len(HEADS) * rh
    end = top + len(LAYERS) * (block_h + gap) - gap
    width, height = right + margin, end + 78
    im = Image.new("RGB", (width * SCALE, height * SCALE), "white")
    draw = ImageDraw.Draw(im)

    def box(x, y, w, h, color):
        draw.rectangle((x*SCALE, y*SCALE, (x+w)*SCALE-1, (y+h)*SCALE-1), fill=color)

    def label(x, y, value, kind="body", size=20, color=INK, align="c", limit=None):
        face = font(kind, size)
        w = face.getlength(value)
        x = round(x*SCALE - w * {"l": 0, "c": 0.5, "r": 1}[align])
        _, y0, _, y1 = face.getbbox(value)
        if x < 0 or x+w > width*SCALE or (limit and w > limit*SCALE):
            raise ValueError(f"Text overflow: {value}")
        draw.text((x, round(y*SCALE - (y0+y1)/2)), value, font=face, fill=color)

    box(margin, 13, right-margin, 6, TEAL)
    label(margin, 54, "0.1B Partial RoPE  ·  逐头 NoPE 绝对贡献份额", "title", 37, align="l")
    label(margin, 100, f"seed 42 复跑    /    第 0–400 步    /    {len(STEPS)} 个检查点    /    6 层 × 12 个查询头",
          "body", 23, SUB, "l")
    label(margin, 138, "各列等宽，训练步数间隔不等。每格显示取整后的百分数，颜色按原始比例计算。",
          "body", 21, SUB, "l")

    # One continuous legend, shared by global and sliding-window layers.
    bar_w = 700
    start = right - 32 - bar_w
    for frac, name, align in [(0, "RoPE 较大", "l"), (0.5, "两项相等", "c"), (1, "NoPE 较大", "r")]:
        label(start + bar_w*frac, 51, name, "title", 21, INK, align)
    for i in range(bar_w):
        box(start + i, 75, 1, 25, shade(i / (bar_w - 1)))
    for pct in (0, 25, 50, 75, 100):
        x = start + bar_w*pct//100
        box(x, 101, 1, 6, SUB)
        label(x, 125, f"{pct}%", "digit", 21, SUB)

    for layer in LAYERS:
        y0 = top + (layer - 1)*(block_h + gap)
        y1 = y0 + header_h
        global_layer = layer == 4
        # Repeat step labels for each layer so a zoomed crop remains readable.
        box(margin, y0, right-margin, header_h-1, INK)
        label(margin+(left-margin)/2, y0+header_h/2, "查询头  /  步数", "title", 16, "white")
        for i, step in enumerate(STEPS):
            x = left + i*cw
            if step % 100 == 0:
                box(x, y0, cw, header_h-1, TEAL)
            label(x+cw/2, y0+header_h/2, str(step), "bold", 17, "white", limit=cw-2)

        yc = y1 + rh*len(HEADS)/2
        box(margin, y1, layer_w-1, rh*len(HEADS), "#eeeaf7" if global_layer else "#e6f2f0")
        for offset, name, size in [(-33, f"第 {layer} 层", 20),
                                   (1, "全局" if global_layer else "局部", 19),
                                   (31, "Global" if global_layer else "SWA", 17)]:
            label(margin+layer_w/2, yc+offset, name, "bold" if offset == 31 else "title",
                  size, "#563c7c" if global_layer else TEAL, limit=layer_w-3)
        for head in HEADS:
            y = y1 + head*rh
            box(left-head_w, y, head_w-1, rh-1, "#ecf1f5")
            label(left-head_w/2, y+rh/2, f"Q{head:02d}", "bold", 17, INK)
            for i, step in enumerate(STEPS):
                x = left + i*cw
                p = shares[layer, head, step]
                rgb = shade(p)
                box(x, y, cw, rh-1, rgb)
                if step and step % 100 == 0:
                    box(x, y, 1, rh-1, "white")
                label(x+cw/2, y+rh/2, str(math.floor(100*p + 0.5)), "digit", 17,
                      ink_for(rgb), limit=cw-2)

    box(margin, end + 14, right-margin, 2, "#dce5eb")
    label(margin, end + 45,
          "每个头的 NoPE 份额 = Σ|未旋转内积| / (Σ|未旋转内积| + Σ|旋转内积|)。各块内先求和再取绝对值，按该层所有可见位置对汇总。",
          "body", 20, SUB, "l")
    label(right, end + 45, "每头 32 维 RoPE + 96 维 NoPE", "body", 20, SUB, "r")
    output = root / "heads_0_400.png"
    im.save(output, dpi=(192, 192))
    print(output, im.size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Directory for heads.csv and output PNG")
    render(parser.parse_args().root)
