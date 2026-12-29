"""Render the window sweep from measured CSVs, using macOS fonts and Pillow.

python3 plot.py [--root DIR] [--only peaks|val_loss]
Missing cells stay blank. The frequency plot uses only sample=visible.
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
WINDOWS = (128, 256, 384, 512, 768, 1024, 1536, 2048)
STEPS = tuple(range(200, 3801, 200)) + (3815,)
LAYERS = (1, 2, 3, 5, 6)
CONSTANTS = (math.pi, 3.657210, 4.493409)
INK, SUB, GRID, TEAL, PALE = "#142f45", "#435e72", "#d8e4eb", "#00695f", "#eff4f7"
CURVES = dict(zip(WINDOWS, ("#c54a24", "#c3870b", "#8a4ca6", "#152f48",
                            "#0b8171", "#2768b1", "#b62c69", "#648323")))
COLORS = ("#142e58", "#163f74", "#1c568a", "#246da0", "#428abc", "#80b5d8",
          "#b2dceb", "#e9f1f0", "#fbda9f", "#f3ac68", "#df793e", "#be5127",
          "#ab3927", "#912623", "#791d24", "#581926")
FONTS = {"cn": ("Hiragino Sans GB", 0), "title": ("Hiragino Sans GB", 2),
         "num": ("Menlo", 0), "bold": ("Menlo", 1)}


@lru_cache(maxsize=64)
def font(kind, size):
    name, index = FONTS[kind]
    return ImageFont.truetype("/System/Library/Fonts/" + name + ".ttc", 2*size, index=index)


class Figure:
    def __init__(self, width, height):
        self.width = width
        self.im = Image.new("RGB", (2*width, 2*height), "white")
        self.g = ImageDraw.Draw(self.im)
        self.box(38, 15, width-76, 6, TEAL)

    def text(self, x, y, s, kind="cn", size=23, color=INK, align="l", limit=None):
        s = str(s)
        face = font(kind, size)
        while limit and face.getlength(s) > 2*limit and size > 13:
            size -= 1
            face = font(kind, size)
        w = face.getlength(s)
        left = round(2*x - {"l": 0, "r": w, "c": w/2}[align])
        if left < 0 or left+w > 2*self.width or (limit and w > 2*limit):
            raise ValueError(f"Text overflow: {s}")
        _, t, _, b = face.getbbox("0" if kind in ("num", "bold") else "国")
        self.g.text((left, round(2*y-(t+b)/2)), s, font=face, fill=color)

    def box(self, x, y, w, h, color):
        self.g.rectangle((round(x*2), round(y*2), round((x+w)*2)-1, round((y+h)*2)-1), fill=color)

    def line(self, pts, color, width=1):
        self.g.line([(round(x*2), round(y*2)) for x,y in pts], fill=color,
                    width=round(width*2), joint="curve")

    def save(self, path):
        self.im.save(path, dpi=(192, 192))
        print(path, self.im.size)
        self.im.close()


def number(cell):
    value = (cell or "").strip()
    if value.lower() in ("", "na", "nan", "none", "null"):
        return None
    n = float(value)
    if not 0 <= n < math.inf:
        raise ValueError(f"Bad observation: {value}")
    return n


def read_peaks(path):
    amps = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["sample"] != "visible":
                continue
            window, layer, head, i = (int(row[k]) for k in ("window", "layer", "head", "i"))
            if window not in WINDOWS or layer not in LAYERS:
                continue
            value = number(row["C"])
            if value is None:
                continue
            key = window, layer, head
            if head not in range(12) or i not in range(16) or i in amps[key]:
                raise ValueError(f"Invalid or duplicated frequency: {key}, {i}")
            amps[key][i] = value
    # As with numpy.argmax, ties inside one head choose the lowest index.
    return {key:max(range(16), key=block.get) for key,block in amps.items() if len(block)==16}


def predict(w, c):
    return math.floor(16*math.log(w/c)/math.log(100000) + .5)


def peaks(root):
    data = read_peaks(root/"frequencies.csv")
    W = 2190
    fig = Figure(W, 1382)
    text, box = fig.text, fig.box
    right = W-38
    counts = {w:Counter(i for (win,_,_),i in data.items() if win == w) for w in WINDOWS}
    modes = {}
    for w, counter in counts.items():
        if sum(counter.values()) == 60:
            modes[w] = sorted(i for i,n in counter.items() if n == max(counter.values()))
    text(38, 70, "局部窗口与 RoPE 主频", "title", 44)
    text(right, 70, f"0.1B  Partial RoPE    /    5 个局部层    /    60 个查询头    /    {len(modes)} 个窗口测齐", "cn", 25, SUB, "r")
    text(38, 134, "每格是该头振幅 C 最大的频率编号 i，编号越大，旋转越慢。", "cn", 25, SUB)
    text(1278, 133, "频率编号", "title", 22, SUB, "r")
    for i, color in enumerate(COLORS):
        x = 1304 + i*53
        box(x, 111, 52, 43, color)
        text(x+26, 132, i, "bold", 21, "white" if i<4 or i>10 else INK, "c")
    # A column tracks the same layer and head index over all window settings.
    top, left, cw, rh, gap = 190, 144, 33, 50, 7
    box(38, top, 100, 86, INK)
    text(88, top+23, "窗口 W", "title", 21, "white", "c")
    text(88, top+64, "token", "num", 18, "white", "c")
    for col, layer in enumerate(LAYERS):
        x0 = left + col*(cw*12+gap)
        box(x0, top, 12*cw, 45, INK)
        text(x0+6*cw, top+22, f"第 {layer} 层", "title", 24, "white", "c")
        for h in range(12):
            x = x0 + h*cw
            box(x, top+46, cw-1, 40, PALE)
            text(x+cw/2, top+66, f"{h:02d}", "bold", 18, SUB, "c")
            for row,w in enumerate(WINDOWS):
                y = top+88+row*rh
                i = data.get((w, layer, h))
                box(x, y, cw-1, rh-2, COLORS[i] if i is not None else "#f4f6f8")
                if i is not None:
                    text(x+cw/2, y+rh/2, i, "bold", 23, "white" if i<4 or i>10 else INK, "c")
    for j,w in enumerate(WINDOWS):
        y = top+88+j*rh
        box(38, y, 100, rh-2, "#e5f3ef" if w==512 else PALE)
        text(88, y+rh/2, w, "bold", 22, TEAL if w==512 else INK, "c")
    text(38, 715, "按层分组，列号 00–11 为查询头。统计范围为各自窗口内全部可见位置对（visible）。", "cn", 22, SUB)
    text(right, 715, "第 4 层为全局注意力，未纳入。", "cn", 22, SUB, "r")
    box(38, 748, W-76, 2, GRID)
    text(38, 803, "60 个头的实测众数与公式预测", "title", 31)
    text(right, 803, "预测编号取 16 × ln(W / c) / ln(100000) 四舍五入后的整数", "cn", 24, SUB, "r")
    y0, label_w, step = 850, 322, 224
    labels = ["窗口 W", "实测众数 i", "取该编号的头数", "预测    c = π",
              "预测    c = 3.657210", "预测    c = 4.493409"]
    for j, title in enumerate(labels):
        y = y0+63*j
        box(38, y, label_w-2, 61, INK if j==0 else PALE)
        text(56, y+30, title, "title", 23, "white" if j==0 else INK)
        for col,w in enumerate(WINDOWS):
            x = 38+label_w+step*col
            found = modes.get(w, [])
            val = ""
            color, ink = "#f3f6f8", SUB
            if j==0:
                val, color, ink = w, INK, "white"
            elif found:
                if j==1:
                    val = (" / " if len(found)<6 else ",").join(map(str, found))
                    color = COLORS[found[0]] if len(found)==1 else "#e6edf2"
                    ink = "white" if len(found)==1 and (found[0]<4 or found[0]>10) else INK
                elif j==2:
                    val = f"{counts[w][found[0]]} / 60"
                else:
                    val = predict(w, CONSTANTS[j-3])
                    if val in found:
                        color, ink = "#d9f1e8", TEAL
            box(x, y, step-2, 61, color)
            if j == 1 and len(found)>9:
                for n, nums in enumerate((found[:8],found[8:])):
                    text(x+step/2, y+17+n*26, ",".join(map(str,nums)), "bold", 17, ink, "c", step-15)
            else:
                text(x+step/2, y+30, val, "bold" if j!=2 else "num", 26 if j!=2 else 21, ink, "c", step-15)
    text(38, 1271, "绿色表示预测命中实测众数。并列时，头数按每个编号分别计算。", "cn", 23, TEAL)
    text(right, 1271, "在这 8 档窗口上，后两个常数给出的整数预测完全相同。", "title", 23, INK, "r")
    text(38, 1328, "每头须有全部 16 个频率的 C 才计入。窗口测齐 60 个头后才展示众数与预测，空白表示数据尚未齐备。", "cn", 22, SUB)
    fig.save(root/"peaks.png")


def read_history(file):
    losses = {w:{} for w in WINDOWS}
    with file.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            t = int(row["step"])
            if t not in STEPS:
                continue
            for w in WINDOWS:
                v = number(row.get(f"w{w}"))
                if v is not None:
                    if t in losses[w]:
                        raise ValueError(f"Duplicate loss for W={w} at step {t}")
                    losses[w][t] = v
    return losses


def axis(numbers):
    low, high = min(numbers), max(numbers)
    span = high-low or .01
    unit = 10 ** math.floor(math.log10(span/6))
    spacing = next(k*unit for k in (1,1.5,2,2.5,3,4,5,6,8,10) if k*unit >= span/6)
    a,b = math.floor(low/spacing+1e-9), math.ceil(high/spacing-1e-9)
    if a==b:
        a,b = a-1,b+1
    places = next(d for d in range(20) if abs(round(spacing,d)-spacing) < spacing*1e-7)
    return (a-.25)*spacing,(b+.25)*spacing,[i*spacing for i in range(a,b+1)],places


def val_loss(root):
    losses = read_history(root/"history.csv")
    diffs = {w:{t:v-losses[512][t] for t,v in seq.items() if t in losses[512]}
             for w,seq in losses.items()}
    complete = {w:seq[3815] for w,seq in losses.items() if 3815 in seq}
    W = 1960
    fig = Figure(W, 1520)
    text, box, line = fig.text, fig.box, fig.line
    right = W-38

    def point(x, y, w, r, solid=False):
        edge = CURVES[w]
        fill = edge if solid else "white"
        if w in (128,512):
            bounds = ((x-r)*2, (y-r)*2, (x+r)*2, (y+r)*2)
            draw = fig.g.ellipse if w==512 else fig.g.rectangle
            draw(bounds, fill=fill, outline=edge, width=4)
        else:
            count = {256:3,384:4,768:3,1024:5,1536:6,2048:4}[w]
            phase = {768:math.pi,2048:math.pi/4}.get(w,0)
            pts = [(x+1.2*r*math.sin(phase+math.tau*i/count),y-1.2*r*math.cos(phase+math.tau*i/count)) for i in range(count)]
            fig.g.polygon([(round(2*a),round(2*b)) for a,b in pts],fill=fill)
            line(pts+[pts[0]],edge,2)

    def key(x,y,w,size=23):
        col = CURVES[w] if losses[w] else "#8695a1"
        if losses[w]:
            line([(x,y),(x+42,y)],col,3.3)
            point(x+21,y,w,6)
        text(x+55,y,w,"bold",size,col)

    def panel(left,top,end,bottom,detail=False,diff=False):
        steps = STEPS[-4:] if detail else STEPS
        data = diffs if diff else losses
        vals = [seq[t] for w,seq in data.items() for t in steps if t in seq and not (diff and w==512)]
        if not vals:
            box(left,top,end-left,bottom-top,"#f6f8fa")
            text((left+end)/2,(top+bottom)/2,"等待同一步的对照数据" if diff else "暂无验证记录","cn",23,SUB,"c")
            return
        low,high,ticks,places = axis(vals+([0] if diff else []))
        X = lambda t:left+(end-left)*(t-steps[0])/(steps[-1]-steps[0])
        Y = lambda v:bottom-(bottom-top)*(v-low)/(high-low)
        if not detail:
            box(X(3400),top,end-X(3400),bottom-top,"#e8f5f2")
        for tick in ticks:
            y=Y(tick)
            line([(left,y),(end,y)],GRID)
            s = f"{tick:.{places}f}" if not diff else f"{tick:+.{places}f}" if tick else "0"
            text(left-15,y,s,"num",20,SUB,"r",105)
        for t in ((3400,3500,3600,3700,3815) if detail else (*range(200,3401,400),3815)):
            x=X(t)
            line([(x,top),(x,bottom)],GRID)
            text(x,bottom+26,t,"num",20,SUB,"c")
        text((left+end)/2,bottom+63,"训练步数","cn",21,SUB,"c")
        if diff:
            line([(left,Y(0)),(end,Y(0))],CURVES[512],2)
        for j,w in enumerate((128,2048,256,1536,384,1024,768,512)):
            if diff and w==512:
                continue
            seq = data[w]
            full = not diff and not detail
            for a,b in zip(steps,steps[1:]):
                if a in seq and b in seq:
                    line([(X(a),Y(seq[a])),(X(b),Y(seq[b]))],CURVES[w],9-j if full else 2.6)
            for t in steps:
                if t in seq and not (t==3800 and not detail and 3815 in seq):
                    point(X(t),Y(seq[t]),w,7-.55*j if full else 5 if detail else 4.1,t==3815)

    text(38,68,"滑动窗口大小与验证损失","title",43)
    text(right,68,"0.1B  Partial RoPE    /    5 个局部层    /    第 4 层为全局注意力","cn",24,SUB,"r")
    text(38,125,"W 为局部层可向前看的最大距离，包含当前位置时最多可见 W + 1 个位置。","cn",23,SUB)
    text(right,125,f"已记录 {len(complete)} 个窗口的第 3815 步损失","title",23,TEAL,"r")
    box(38,163,W-76,70,PALE)
    text(62,198,"窗口 W","title",24)
    for n,w in enumerate(WINDOWS):
        key(230+n*211,198,w)
    box(1148,273,2,1104,GRID)
    text(38,287,"验证损失","title",30)
    text(1100,287,"浅绿色区域在右侧放大","cn",21,TEAL,"r")
    panel(140,343,1098,695)
    text(1185,287,"训练末段放大","title",30)
    text(right,287,"第 3400–3815 步","cn",22,SUB,"r")
    panel(1295,343,1890,695,detail=True)
    box(38,793,W-76,2,GRID)
    text(38,850,"与 W = 512 的损失差","title",30)
    text(1100,850,"各窗口减去同一步对照值，负值表示损失更低","cn",21,SUB,"r")
    panel(140,908,1098,1288,diff=True)
    text(1185,850,"第 3815 步","title",30)
    text(right,850,"损失越低越好","cn",22,SUB,"r")
    box(1185,907,right-1185,51,INK)
    for x,label,align in [(1210,"窗口 W","l"),(1571,"验证损失","r"),(1896,"相对 W = 512","r")]:
        text(x,932,label,"title",21,"white",align)
    for j,w in enumerate(WINDOWS):
        y=958+j*52
        best=w in complete and complete[w]==min(complete.values())
        box(1185,y,right-1185,51,"#dcf3e9" if best else "#edf3f7" if j%2 else "#f8fafc")
        key(1210,y+25,w,21)
        if w in complete:
            text(1571,y+25,f"{complete[w]:.6f}","bold" if best else "num",22,TEAL if best else INK,"r")
        if 3815 in diffs[w]:
            d=diffs[w][3815]
            text(1896,y+25,f"{d:+.6f}" if d else "0.000000","num",22,TEAL if d<0 else SUB,"r")
    box(38,1400,W-76,2,GRID)
    text(38,1438,"使用训练日志的验证记录，按实际步数连接相邻实测点。实心标记表示终点，绿色表行表示已记录的最低终点损失。","cn",22,SUB)
    text(38,1484,"差值按未取整的日志值计算。空白表示该步尚无记录或缺少同一步的 W = 512 对照。","cn",22,SUB)
    fig.save(root/"val_loss.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--only",choices=("peaks","val_loss"))
    args = parser.parse_args()
    for plot,source in [(peaks,"frequencies.csv"),(val_loss,"history.csv")]:
        if args.only is None and not (args.root/source).exists():
            continue
        if args.only in (None,plot.__name__):
            plot(args.root)
