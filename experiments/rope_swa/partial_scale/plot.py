"""Plot validation losses recorded by training. Run python3 plot.py [--root DIR]."""
from __future__ import annotations

import argparse
import csv
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
REF, BASE = "partial47172", "baseline"
MODELS = (REF, "p64", "p32", "p16", BASE)
TITLES = {REF: "√128  配套 47172", BASE: "√128  原始 baseline",
          "p64": "√64", "p32": "√32", "p16": "√16"}
COLOR = {REF: "#214d89", "p64": "#00816e", "p32": "#8245a6",
         "p16": "#c65313", BASE: "#5b6c7b"}
INK, SUB, GRID, TEAL = "#152f44", "#445e72", "#d7e3eb", "#00695f"
STEPS = tuple(range(200, 3801, 200)) + (3815,)
FONT = {"cn": ("Hiragino Sans GB.ttc", 0), "title": ("Hiragino Sans GB.ttc", 2),
        "digit": ("Menlo.ttc", 0), "bold": ("Menlo.ttc", 1)}
SCALE = 2


def read_history(file):
    data = {m: {} for m in MODELS}
    with file.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            step = int(row["step"])
            for model in MODELS:
                loss = float(row[model])
                if step in data[model] or not math.isfinite(loss) or loss < 0:
                    raise ValueError(f"Invalid or duplicated {model} at step {step}")
                data[model][step] = loss
    if sorted(data[REF]) != list(STEPS):
        raise ValueError(f"Expected exactly these validation steps: {STEPS}")
    return data


@lru_cache(maxsize=48)
def font(style, size):
    name, index = FONT[style]
    return ImageFont.truetype(str(Path("/System/Library/Fonts") / name), size*SCALE, index=index)


def scale(values, count=6):
    """Choose readable ticks while preserving a linear axis and every point."""
    low, high = min(values), max(values)
    span = high-low or 0.01
    unit = 10**math.floor(math.log10(span/count))
    spacing = next(x*unit for x in (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if x*unit >= span/count)
    left = math.floor(low/spacing + 1e-9)
    right = math.ceil(high/spacing - 1e-9)
    if left == right:
        left, right = left-1, right+1
    decimals = next(d for d in range(15) if abs(round(spacing, d) - spacing) <= spacing*1e-8)
    return (left-.22)*spacing, (right+.22)*spacing, [i*spacing for i in range(left, right+1)], decimals


def render(root):
    losses = read_history(root / "history.csv")
    delta = {m: {t: losses[m][t] - losses[REF][t] for t in STEPS} for m in MODELS}
    order = sorted(MODELS, key=lambda m: losses[m][3815])
    w, h = 1900, 1440
    image = Image.new("RGB", (w*SCALE, h*SCALE), "white")
    draw = ImageDraw.Draw(image)

    def pixel(x):
        return round(SCALE*x)

    def label(x, y, value, face="cn", size=22, color=INK, align="l", limit=None):
        f = font(face, size)
        while limit and f.getlength(value) > pixel(limit) and size > 15:
            size -= 1
            f = font(face, size)
        length = f.getlength(value)
        px = round(pixel(x) - {"c": .5, "l": 0, "r": 1}[align]*length)
        if px < 0 or px+length > w*SCALE or (limit and length > pixel(limit)):
            raise ValueError(f"Text overflow: {value}")
        _, a, _, b = f.getbbox("0" if face in ("digit", "bold") else "国")
        draw.text((px, round(pixel(y)-(a+b)/2)), value, font=f, fill=color)

    def box(x, y, width, height, color):
        draw.rectangle((pixel(x), pixel(y), pixel(x+width)-1, pixel(y+height)-1), fill=color)

    def line(points, color, width=1):
        draw.line([(pixel(x), pixel(y)) for x, y in points], fill=color, width=pixel(width), joint="curve")

    def curve(points, model, width):
        """The historical baseline uses dashes in all panels and legends."""
        if model != BASE:
            line(points, COLOR[model], width)
            return
        for (x, y), (u, v) in zip(points, points[1:]):
            length = math.hypot(u-x, v-y)
            for i in range(0, math.ceil(length), 15):
                line([(x+(u-x)*s/length, y+(v-y)*s/length)
                      for s in (i, min(length, i+9))], COLOR[model], width)

    def marker(x, y, model, radius=5, filled=False):
        edge = COLOR[model]
        fill = edge if filled else "white"
        if model in (REF, BASE):
            bounds = (pixel(x-radius), pixel(y-radius), pixel(x+radius), pixel(y+radius))
            shape = draw.ellipse if model == REF else draw.rectangle
            shape(bounds, fill=fill, outline=edge, width=pixel(2.1))
            return
        n = {"p64": 4, "p32": 3, "p16": 6}[model]
        r = radius*1.22
        corners = [(x+r*math.sin(math.tau*i/n), y-r*math.cos(math.tau*i/n)) for i in range(n)]
        draw.polygon([(pixel(a), pixel(b)) for a, b in corners], fill=fill)
        line(corners + [corners[0]], edge, 2.1)

    def key(x, y, model, size=23, width=50):
        curve([(x, y), (x+width, y)], model, 3.4)
        marker(x+width/2, y, model, 6)
        label(x+width+14, y, TITLES[model], "title", size, COLOR[model])

    def panel(left, top, right, bottom, detail=False, difference=False):
        ts = STEPS[-4:] if detail else STEPS
        vals = delta if difference else losses
        lo, hi, ticks, places = scale([vals[m][t] for m in MODELS for t in ts])
        sx = lambda t: left+(right-left)*(t-ts[0])/(ts[-1]-ts[0])
        sy = lambda y: bottom-(bottom-top)*(y-lo)/(hi-lo)
        if not detail:
            box(sx(3400), top, right-sx(3400), bottom-top, "#eaf6f3")
        for tick in ticks:
            y = sy(tick)
            line([(left, y), (right, y)], GRID)
            text = f"{tick:.{places}f}"
            if difference:
                text = "0" if tick == 0 else f"{tick:+.{places}f}"
            label(left-14, y, text, "digit", 20, SUB, "r", 100)
        xticks = (3400, 3500, 3600, 3700, 3815) if detail else (*range(200, 3401, 400), 3815)
        for t in xticks:
            x = sx(t)
            line([(x, top), (x, bottom)], GRID)
            label(x, bottom+25, str(t), "digit", 20, SUB, "c")
        label((right+left)/2, bottom+60, "训练步数", "cn", 21, SUB, "c")
        if difference:
            line([(left, sy(0)), (right, sy(0))], COLOR[REF], 2.4)
        # At full scale the curves nearly coincide. Preserve each stroke by
        # drawing broad lines first and a narrow foreground line last.
        full = not detail and not difference
        for j, m in enumerate((BASE, REF, "p64", "p32", "p16")):
            if difference and m == REF:
                continue
            points = [(sx(t), sy(vals[m][t])) for t in ts]
            curve(points, m, (10, 8, 6, 4, 2.3)[j] if full else 3.2)
            for t, (x, y) in zip(ts, points):
                if t == 3800 and not detail:
                    continue
                marker(x, y, m, radius=6 if detail else (7-j*.8 if full else 4.3), filled=t == 3815)

    box(39, 16, w-78, 6, TEAL)
    label(39, 70, "Partial RoPE 旋转项的缩放与验证损失", "title", 42)
    label(w-39, 70, "0.1B    /    6 层    /    12 个查询头    /    每头 128 维", "cn", 24, SUB, "r")
    label(39, 124, "六层的 16 对旋转维度使用下列除数。其余 96 维 NoPE 的内积始终除以 √128。", "cn", 24, SUB)
    label(w-39, 124, "四卡匹配对照为作业 47172", "title", 23, COLOR[REF], "r")
    box(39, 162, w-78, 72, "#f0f5f8")
    label(64, 198, "旋转项除数", "title", 24)
    for xpos, m in zip((267, 692, 943, 1194, 1450), MODELS):
        key(xpos, 198, m, 25, 60)
    box(1120, 272, 1.5, 1026, GRID)
    label(39, 286, "完整验证曲线", "title", 30)
    label(1077, 286, "每组 20 个日志点，浅绿区域在右侧放大", "cn", 21, TEAL, "r")
    panel(135, 338, 1072, 675)
    label(1160, 286, "训练末段放大", "title", 30)
    label(w-39, 286, "第 3400–3815 步", "cn", 22, SUB, "r")
    panel(1260, 338, 1832, 675, detail=True)
    box(39, 770, w-78, 1.5, GRID)
    label(39, 821, "相对 47172 的损失差", "title", 30)
    label(1077, 821, "各组减去同一步的对照值，负值表示损失更低", "cn", 21, SUB, "r")
    panel(135, 877, 1072, 1226, difference=True)
    label(1160, 821, "第 3815 步排名", "title", 30)
    label(w-39, 821, "验证损失越低越好", "cn", 21, SUB, "r")
    x0, top, tw = 1160, 876, 701
    box(x0, top, tw, 55, INK)
    for xx, val, align in [(x0+30, "名次", "c"), (x0+80, "旋转项除数", "l"),
                           (1667, "验证损失", "r"), (1845, "相对 47172", "r")]:
        label(xx, top+27, val, "title", 20, "white", align)
    for rank, model in enumerate(order, 1):
        y = top+55+(rank-1)*69
        bg = "#e2f3ed" if rank == 1 else "#edf3f7" if rank % 2 == 0 else "#f8fafc"
        box(x0, y, tw, 68, bg)
        label(x0+30, y+34, str(rank), "bold", 23, TEAL if rank == 1 else SUB, "c")
        key(x0+76, y+34, model, 20, 35)
        label(1667, y+34, f"{losses[model][3815]:.6f}", "bold" if rank == 1 else "digit", 22, INK, "r")
        d = delta[model][3815]
        label(1845, y+34, f"{d:+.6f}" if d else "0.000000", "digit", 22, TEAL if d < 0 else SUB, "r")
    box(39, 1321, w-78, 1.5, GRID)
    label(39, 1357, "数据来自训练日志，包含第 200–3800 步每 200 步的验证记录和第 3815 步的终点记录。", "cn", 21, SUB)
    label(39, 1400, "实心点表示训练终点。曲线按实际步数连接。差值按未取整的日志值计算，排名仅依据终点日志，未使用逐行复评结果。", "cn", 21, SUB)
    dest = root / "val_loss.png"
    image.save(dest, dpi=(192, 192))
    print(dest, image.size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    render(parser.parse_args().root)
