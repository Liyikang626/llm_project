"""Make table.png from the per-head scores in heads.csv (Pillow, macOS fonts)."""
from __future__ import annotations

import csv
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
SCALE = 2
W, H = 1740, 1812
LEFT, RIGHT = 42, W - 42
GRID_X, CW, RH = 270, 238, 43
INK, SECONDARY = "#132f42", "#425d70"
TEAL, AMBER = "#00675d", "#98470d"
PALE_TEAL, PALE_AMBER = "#dcf2ee", "#fee9d4"
SUBTLE, RULE = "#f0f4f8", "#cbd9e1"


def read(base):
    data = {}
    cols = ["slope", "mean_abs_qk", "mean_abs_bias", "attn_abs_qk", "attn_abs_bias"]
    with (base / "heads.csv").open(encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            layer, head = int(row["layer"]), int(row["head"])
            key = (layer, head)
            assert key not in data, key
            item = {name: float(row[name]) for name in cols}
            assert all(math.isfinite(v) and v >= 0 for v in item.values()), key
            if layer == 4:
                assert item["slope"] == item["mean_abs_bias"] == item["attn_abs_bias"] == 0
            data[key] = item
    assert set(data) == {(l, h) for l in range(1, 7) for h in range(12)}
    for h in range(12):
        assert len({data[l, h]["slope"] for l in (1, 2, 3, 5, 6)}) == 1
    return data


@lru_cache(maxsize=32)
def font(kind, size):
    file, index = {"h": ("Hiragino Sans GB.ttc", 2), "t": ("Hiragino Sans GB.ttc", 0),
                   "b": ("Menlo.ttc", 1), "n": ("Menlo.ttc", 0)}[kind]
    return ImageFont.truetype(str(Path("/System/Library/Fonts") / file), size * SCALE, index=index)


def render(base=ROOT):
    table = read(base)
    image = Image.new("RGB", (W*SCALE, H*SCALE), "white")
    draw = ImageDraw.Draw(image)

    def text(x, y, msg, kind="t", size=23, color=INK, align="l"):
        f = font(kind, size)
        span = f.getlength(msg)
        start = x*SCALE - span*{"l": 0, "c": .5, "r": 1}[align]
        _, top, _, bottom = f.getbbox(msg)
        assert start >= 0 and start+span <= W*SCALE, msg
        draw.text((round(start), round(y*SCALE-(top+bottom)/2)), msg, font=f, fill=color)

    def box(x, y, w, h, col):
        draw.rectangle((x*SCALE, y*SCALE, (x+w)*SCALE-1, (y+h)*SCALE-1), fill=col)

    def cell(cx, cy, q, b, off):
        if off or q == b:
            fill, accent = SUBTLE, SECONDARY
        elif q > b:
            fill, accent = PALE_TEAL, TEAL
        else:
            fill, accent = PALE_AMBER, AMBER
        box(cx-CW//2+1, cy-RH//2, CW-2, RH-2, fill)
        dec = 2
        while dec < 5 and q != b and round(q, dec) == round(b, dec):
            dec += 1
        left, right = f"{q:.{dec}f}", f"{b:.{dec}f}"
        symbol = ">" if q > b else "<" if q < b else "="
        size = min(24, int(95 / (.61*max(len(left), len(right)))))
        text(cx-22, cy, left, "b" if q > b else "n", size, accent if q > b else INK, "r")
        text(cx, cy, symbol, "b", 23, accent, "c")
        text(cx+22, cy, right, "b" if q < b else "n", size, accent if q < b else INK)

    def panel(y, title, description, prefix):
        qk, bias = prefix+"_abs_qk", prefix+"_abs_bias"
        active = [r for (l, h), r in table.items() if l != 4]
        nwins = sum(row[qk] > row[bias] for row in active)
        bwins = sum(row[qk] < row[bias] for row in active)
        text(LEFT, y, title, "h", 32)
        text(1100, y, "60 个局部头中", "t", 23, SECONDARY)
        text(1450, y, f"点积较大  {nwins:2d}", "h", 25, TEAL, "r")
        text(RIGHT, y, f"偏置较大  {bwins:2d}", "h", 25, AMBER, "r")
        text(LEFT, y+45, description, "t", 23, SECONDARY)
        top = y+80
        box(LEFT, top, RIGHT-LEFT, 49, INK)
        text(90, top+24, "查询头", "h", 21, "white", "c")
        text(198, top+24, "局部斜率", "h", 21, "white", "c")
        for l in range(1, 7):
            cx = GRID_X+(l-1)*CW+CW//2
            if l == 4:
                box(cx-CW//2, top, CW, 49, "#476279")
            text(cx, top+24, f"第 {l} 层  ·  "+("全局" if l == 4 else "局部"),
                 "h", 22, "white", "c")
        for h in range(12):
            cy = top+51+h*RH+(h//3)*5+RH//2
            if h in (3, 6, 9):
                box(LEFT, cy-RH//2-4, RIGHT-LEFT, 1, RULE)
            text(90, cy, f"Q{h:02d}", "b", 23, INK, "c")
            text(GRID_X-16, cy, f"{table[1,h]['slope']:.6f}", "n", 22, SECONDARY, "r")
            for l in range(1, 7):
                row = table[l,h]
                cell(GRID_X+(l-1)*CW+CW//2, cy, row[qk], row[bias], l == 4)

    box(LEFT, 16, RIGHT-LEFT, 6, TEAL)
    text(LEFT, 72, "0.1B  ·  SWA16 + ALiBi    各头的点积与位置偏置", "h", 42)
    text(RIGHT, 74, "缩放后、Softmax 前的绝对值均值", "t", 25, SECONDARY, "r")
    text(LEFT, 135, "每格左侧为点积 |q·k| / √128，右侧为偏置大小 s × 距离。", "h", 25)
    for x, fill, col, label in [(1085, PALE_TEAL, TEAL, "点积较大"), (1283, PALE_AMBER, AMBER, "偏置较大"),
                                (1480, SUBTLE, SECONDARY, "未加偏置")]:
        box(x, 115, 180, 41, fill)
        text(x+90, 135, label, "h", 22, col, "c")
    panel(205, "01    全部可见位置对等权",
          "同一文档内取全部因果可见位置对。局部层每头 195,817,384 对，最大距离 512。全局层每头 658,159,463 对。", "mean")
    box(LEFT, 895, RIGHT-LEFT, 2, RULE)
    panel(944, "02    按模型实际分配的注意力加权",
          "对每个查询，按加入 ALiBi 后的 Softmax 权重分别求两项的绝对值均值，再对查询等权平均。", "attn")
    box(LEFT, 1638, RIGHT-LEFT, 2, RULE)
    text(LEFT, 1680, "点积包含应用部分 RoPE 后的全部 128 维。实际偏置为负，距离为 0 时偏置为 0。第 4 层仅显示点积与零偏置的对照。", "t", 23, SECONDARY)
    text(LEFT, 1725, "大小关系按未舍入数值判定。两项大小的比较只说明打分尺度，无法单独确定哪个键获得最高注意力。", "t", 23, SECONDARY)
    text(LEFT, 1770, "验证集  ·  ClimbMix、MegaMath-Web-Pro、SwallowCode-v2，共 32 行、524,288 个查询位置。", "t", 22, SECONDARY)
    image.save(base / "table.png")
    print(base / "table.png", image.size)


if __name__ == "__main__":
    render()
