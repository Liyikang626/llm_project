"""Validation log and visible SWA peak summaries. Run python3 plot.py [--root DIR]."""
from __future__ import annotations

import argparse
import csv
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
REF, REVERSE = "w512", "r512"
WINDOWS = {"w512": 512, "d480": 480, "d512": 512, "d544": 544, "r512": 512}
MODELS = tuple(WINDOWS)
LABEL = dict(zip(MODELS, ("原频率", "加密", "加密", "加密", "逆序")))
TITLES = {m: m+"  "+LABEL[m] for m in MODELS}
COLOR = dict(zip(MODELS, ("#34485c", "#2764a3", "#00816e", "#bd4e17", "#8245a6")))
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


def val_loss(root):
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
        """The reversed grid uses dashes in all panels and legends."""
        if model != REVERSE:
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
        if model in (REF, REVERSE):
            bounds = (pixel(x-radius), pixel(y-radius), pixel(x+radius), pixel(y+radius))
            shape = draw.ellipse if model == REF else draw.rectangle
            shape(bounds, fill=fill, outline=edge, width=pixel(2.1))
            return
        n = {"d480": 4, "d512": 3, "d544": 6}[model]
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
        for j, m in enumerate((REVERSE, REF, "d480", "d512", "d544")):
            if difference and m == REF:
                continue
            points = [(sx(t), sy(vals[m][t])) for t in ts]
            curve(points, m, (10, 8, 6, 4, 2.3)[j] if full else 3.2)
            for t, (x, y) in zip(ts, points):
                if t == 3800 and not detail:
                    continue
                marker(x, y, m, radius=6 if detail else (7-j*.8 if full else 4.3), filled=t == 3815)

    box(39, 16, w-78, 6, TEAL)
    label(39, 70, "局部层加密 RoPE 频率后的验证损失", "title", 42)
    label(w-39, 70, "0.1B    /    6 层    /    12 个查询头    /    每头 128 维", "cn", 24, SUB, "r")
    label(39, 124, "d480、d512、d544 共用一张加密频率表。r512 仅反向分配中间 9 对频率。", "cn", 24, SUB)
    label(w-39, 124, "w512 复用作业 47172 的原频率权重", "title", 23, COLOR[REF], "r")
    box(39, 162, w-78, 72, "#f0f5f8")
    label(64, 198, "模型与窗口", "title", 24)
    for xpos, m in zip((265, 610, 917, 1224, 1531), MODELS):
        key(xpos, 198, m, 25, 60)
    box(1120, 272, 1.5, 1026, GRID)
    label(39, 286, "完整验证曲线", "title", 30)
    label(1077, 286, "每组 20 个日志点，浅绿区域在右侧放大", "cn", 21, TEAL, "r")
    panel(135, 338, 1072, 675)
    label(1160, 286, "训练末段放大", "title", 30)
    label(w-39, 286, "第 3400–3815 步", "cn", 22, SUB, "r")
    panel(1260, 338, 1832, 675, detail=True)
    box(39, 770, w-78, 1.5, GRID)
    label(39, 821, "相对 w512 的损失差", "title", 30)
    label(1077, 821, "各组减去同一步的对照值，负值表示损失更低", "cn", 21, SUB, "r")
    panel(135, 877, 1072, 1226, difference=True)
    label(1160, 821, "第 3815 步排名", "title", 30)
    label(w-39, 821, "验证损失越低越好", "cn", 21, SUB, "r")
    x0, top, tw = 1160, 876, 701
    box(x0, top, tw, 55, INK)
    for xx, val, align in [(x0+30, "名次", "c"), (x0+80, "模型与窗口", "l"),
                           (1667, "验证损失", "r"), (1845, "相对 w512", "r")]:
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
    label(39, 1357, "组名中的数字是局部窗口 W。第 4 层均为全局注意力。w512 为历史对照，其余四组从头训练。", "cn", 21, SUB)
    label(39, 1400, "实心点表示训练终点。曲线按实际步数连接。差值按未取整的日志值计算，排名仅依据终点日志，未使用逐行复评结果。", "cn", 21, SUB)
    dest = root / "val_loss.png"
    image.save(dest, dpi=(192, 192))
    print(dest, image.size)


SWA = (1, 2, 3, 5, 6)
A, B = 2.4, 5.3
TARGETS = (
    (math.pi, "π", "半周期", "#3a578b"),
    (3.43, "3.43", "上一轮拟合", "#a44c2b"),
    (3.657210, "3.65721", "余弦方差", "#00736a"),
    (4.493409, "4.493409", "二维协方差", "#78569d"),
)


def load_heads(file):
    """Count winners across all 16 planes before cropping the plotted x range."""
    groups = {m:{(l,h):{} for l in SWA for h in range(12)} for m in MODELS}
    xs = {m:{} for m in MODELS}
    with file.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["sample"] != "visible" or int(row["layer"]) not in SWA:
                continue
            m = row["mode"]
            l, h, i, w = (int(row[k]) for k in ("layer","head","i","window"))
            u, theta, x, c = (float(row[k]) for k in ("u","theta","x","C"))
            k = (l,h)
            if w != WINDOWS[m] or not 0 <= h < 12 or not 0 <= i < 16 or i in groups[m][k]:
                raise ValueError(f"Invalid or repeated row: {m}, L{l}, Q{h}, i={i}")
            expected = i
            if m != REF:
                if 6 <= i <= 14:
                    expected = (86-(i-6) if m == REVERSE else 78+i-6)/12
                elif i == 15:
                    expected = 8
            if not (math.isclose(u,expected,abs_tol=5e-6)
                    and math.isclose(theta,100000**(-expected/16),rel_tol=1e-5)
                    and math.isclose(x,w*theta,rel_tol=1e-5)
                    and math.isclose(xs[m].setdefault(i,x),x)
                    and 0 <= c < math.inf):
                raise ValueError(f"Inconsistent grid or amplitude: {m}, L{l}, Q{h}, i={i}")
            groups[m][k][i] = c
    records = {}
    for m,heads in groups.items():
        votes = [0]*16
        for key,amp in heads.items():
            if len(amp) != 16:
                raise ValueError(f"Missing frequencies for {m}, layer/head {key}")
            votes[max(range(16),key=amp.get)] += 1
        assert sum(votes) == len(heads) == 60
        # Sort by true W*theta, not by physical slot in r512.
        records[m] = sorted((xs[m][i],votes[i],math.fsum(a[i] for a in heads.values())/60)
                            for i in range(16))
        if sum(A <= x <= B for x,_,_ in records[m]) != (1 if m==REF else 9):
            raise ValueError(f"Unexpected number of frequencies for {m} in the focus region")
    return records


def dense_peaks(root):
    rows = load_heads(root/"frequencies.csv")
    visible = {m:[r for r in rows[m] if A<=r[0]<=B] for m in MODELS}
    width, height = 2318, 2080
    im = Image.new("RGB", (2*width,2*height), "white")
    draw = ImageDraw.Draw(im)
    right = width-38

    def box(x,y,w,h,fill):
        if w>0 and h>0:
            draw.rectangle((round(2*x),round(2*y),round(2*(x+w))-1,round(2*(y+h))-1),fill=fill)

    def line(coords,c,w=1):
        draw.line([(round(2*x),round(2*y)) for x,y in coords],fill=c,width=round(2*w),joint="curve")

    def text(x,y,label,kind="cn",size=22,col=INK,align="l",limit=None):
        label=str(label)
        f=font(kind,size)
        while limit and f.getlength(label)>2*limit and size>14:
            size-=1
            f=font(kind,size)
        w=f.getlength(label)
        start=round(2*x-{"l":0,"c":w/2,"r":w}[align])
        if start<0 or start+w>2*width or (limit and w>2*limit):
            raise ValueError(f"Text overflow: {label}")
        _,top,_,bottom=f.getbbox("0" if kind in ("digit","bold") else "国")
        draw.text((start,round(2*y-(top+bottom)/2)),label,font=f,fill=col)

    def dot(x,y,r,c,solid=False):
        draw.ellipse((2*(x-r),2*(y-r),2*(x+r),2*(y+r)),
                     fill=c if solid else "white",outline=c,width=4)

    box(38,14,width-76,6,TEAL)
    text(38,65,"加密 RoPE 频率后，主频集中在哪个角跨度？","title",41)
    text(right,65,"0.1B  Partial RoPE    /    5 个局部层    /    每组 60 个查询头","cn",25,SUB,"r")
    text(38,122,"横轴 x = Wθ，单位为弧度。每头从全部 16 个频率中选出振幅 C 最大的一项。右图对 60 个头的 C 直接取平均。","cn",23,SUB)
    text(right,122,"实际可见位置对   /   visible","title",23,TEAL,"r")
    box(38,159,width-76,64,"#f0f5f8")
    text(60,191,"候选角跨度","title",23)
    for xpos,(_,tag,name,color) in zip((290,692,1160,1697),TARGETS):
        for dy in range(-19,18,10):
            box(xpos,191+dy,3,6,color)
        text(xpos+21,191,tag+"    "+name,"title",23,color)
    boundaries=((225,1132),(1320,2250))
    text(38,270,"主频分布   /   头数","title",29)
    text(1132,270,"柱顶为头数，空心点表示没有头选中该频率","cn",21,SUB,"r")
    text(1218,270,"逐频平均振幅 C","title",29)
    text(right,270,"实心点为放大区间内的最大均值","cn",21,SUB,"r")
    top, stride, extent = 339, 157, 110
    box(1176,248,2,877,GRID)
    for col,(x0,x1) in enumerate(boundaries):
        X = lambda x:x0+(x1-x0)*(x-A)/(B-A)
        max_c=max(c for group in visible.values() for x,n,c in group)
        multiple=5 if max_c>10 else 1
        cap=60 if col==0 else max(multiple,math.ceil(max_c/multiple)*multiple)
        for val,tag,_,color in TARGETS:
            text(X(val),318,tag,"bold",18,color,"c")
        for index,m in enumerate(MODELS):
            color=COLOR[m]
            y0=top+index*stride
            baseline=y0+extent+20
            Y=lambda v:baseline-v/cap*extent
            if index%2:
                box(x0,y0,x1-x0,extent+21,"#f6f9fb")
            if col==0:
                outside=60-sum(v for x,v,c in visible[m])
                box(38,y0+15,5,102,color)
                text(57,y0+30,m,"bold",26,color)
                text(57,y0+67,LABEL[m],"title",21,color)
                text(57,y0+102,f"图外 {outside} 头","cn",19,SUB)
            for q in (0,cap/2,cap):
                line([(x0,Y(q)),(x1,Y(q))],GRID,1.4 if q==0 else 1)
                text(x0-15,Y(q),f"{q:g}","digit",18,SUB,"r")
            for val,_,_,c in TARGETS:
                for y in range(y0,baseline-4,10):
                    box(X(val)-.75,y,1.5,5,c)
            if col==0:
                for x,n,_ in visible[m]:
                    px=X(x)
                    if n:
                        box(px-12,Y(n),24,baseline-Y(n),color)
                        text(px,Y(n)-14,n,"bold",20,color,"c")
                    else:
                        dot(px,baseline,3.5,color)
            else:
                points=[(X(x),Y(c)) for x,_,c in visible[m]]
                winner=max(visible[m],key=lambda r:r[2])
                if len(points)>1:
                    line(points,color,3.3)
                for x,_,c in visible[m]:
                    dot(X(x),Y(c),6.7 if c==winner[2] else 4.7,color,c==winner[2])
                x,_,c=winner
                box(X(x)-38,Y(c)-30,76,22,"white")
                text(X(x),Y(c)-19,f"{c:.3f}","bold",19,color,"c",77)
        y=top+4*stride+20+extent
        for x in (2.4,2.8,3.2,3.6,4.0,4.4,4.8,5.3):
            box(X(x)-.5,y,1,7,SUB)
            text(X(x),y+26,f"{x:.1f}","digit",20,SUB,"c")
        text((x0+x1)/2,y+61,"角跨度 Wθ（弧度）","cn",21,SUB,"c")
    box(38,1188,width-76,2,GRID)
    text(38,1232,"全部 16 个频率    /    按角跨度从小到大排列","title",29)
    text(right,1232,"浅蓝标出上图范围 2.4–5.3，深色标出每组的最多票数和最大平均振幅。","cn",21,SUB,"r")
    # Use the complete grid, including off-band peaks, on the same page.
    left,cell,ystart,rh = 280,125,1278,39
    for j,m in enumerate(MODELS):
        y=ystart+j*(3*rh+10)
        color=COLOR[m]
        box(38,y,119,3*rh-1,color)
        text(97,y+39,m,"bold",23,"white","c")
        text(97,y+80,LABEL[m],"title",19,"white","c")
        for k,name in enumerate(("Wθ","头数","平均 C")):
            box(158,y+k*rh,left-159,rh-1,"#ecf2f6")
            text(218,y+k*rh+rh//2,name,"title",19,SUB,"c")
        max_n=max(n for _,n,_ in rows[m])
        max_amp=max(c for _,_,c in rows[m])
        for i,(x,n,c) in enumerate(rows[m]):
            start=left+i*cell
            for k,v in enumerate((x,n,c)):
                high=(k==1 and n==max_n) or (k==2 and c==max_amp)
                bg=color if high else "#dfeef8" if A<=x<=B else "#f4f6f9"
                box(start,y+k*rh,cell-2,rh-1,bg)
                val=str(n) if k==1 else f"{v:.4g}" if v<.01 else f"{v:.3f}"
                text(start+(cell-2)/2,y+k*rh+rh//2,val,"bold" if high else "digit",19,
                     "white" if high else INK if k!=1 or n else "#788b99","c",cell-10)
    box(38,1923,width-76,2,GRID)
    text(38,1960,"每组共 60 票，包含横轴范围外的主频。原频率 w512 在放大区间内只有一个频率点，新模型有九个。第 4 层全局注意力不参与统计。","cn",22,SUB)
    text(38,2005,"d480、d512、d544 共用加密频率表。r512 仅逆序分配中间九个频率。组名数字为局部窗口 W，w512 复用 47172 权重。","cn",22,SUB)
    text(38,2050,"图中只在实测频率处取值，连线用于读图。最大 C 落在网格边界时，无法据此精确定位连续最优角跨度。","cn",21,TEAL)
    dest=root/"dense_peaks.png"
    im.save(dest,dpi=(192,192))
    print(dest,im.size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--only", choices=("dense_peaks","val_loss"))
    args=parser.parse_args()
    for func in (dense_peaks,val_loss):
        if args.only in (None,func.__name__):
            func(args.root)
