"""Render the 0.1B experiment's trajectory and independent reference from layers.csv.

Run python3 -B plot.py on macOS with Pillow. --root accepts a separate folder
containing the CSV and receives the rendered PNG.
"""
from __future__ import annotations

import argparse
import csv
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
LAYERS = (1, 2, 3, 5, 6)
STEPS = (*range(0, 3801, 200), 3815)
COLORS = {1: "#2760a2", 2: "#db7718", 3: "#7b47a6", 5: "#008575", 6: "#bf3a5e"}
INK, SUB, GRID = "#152e43", "#425d72", "#dce5eb"
TEAL, GRAY = "#00695f", "#758190"
SCALE = 2
FONTS = {
    "body": ("Hiragino Sans GB.ttc", 0), "title": ("Hiragino Sans GB.ttc", 2),
    "digit": ("Menlo.ttc", 0), "bold": ("Menlo.ttc", 1),
}


def isotropic_share():
    # For independent unit vectors U,V, E|U_J.V_J| = E||U_J|| E|V_1|.
    # ||U_J||^2 follows Beta(k/2, (128-k)/2); common Γ factors cancel.
    def factor(k):
        return math.exp(math.lgamma((k+1)/2)-math.lgamma(k/2))
    return factor(96)/(factor(96)+factor(32))


def load(path):
    trajectory = {layer: {} for layer in LAYERS}
    reference = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            layer = int(row["layer"])
            run, step = row["run"], int(row["step"])
            if layer not in LAYERS or run not in ("trajectory", "baseline_final"):
                continue
            p = float(row["nope_share"])
            assert 0 <= p <= 1
            assert math.isclose(p+float(row["rope_share"]), 1., abs_tol=1e-6)
            if run == "trajectory" and step in STEPS:
                assert step not in trajectory[layer]
                trajectory[layer][step] = p
            elif run == "baseline_final":
                assert layer not in reference and step == 3815
                reference[layer] = p
    if set(reference) != set(LAYERS) or any(set(t) != set(STEPS) for t in trajectory.values()):
        raise ValueError("Expected 21 trajectory checkpoints and one independent endpoint per SWA layer")
    return trajectory, reference


@lru_cache(maxsize=32)
def font(kind, size):
    file, index = FONTS[kind]
    return ImageFont.truetype(str(Path("/System/Library/Fonts")/file), round(SCALE*size), index=index)


def separated(labels, low, high, gap):
    # Order-preserving positions for the end labels. Move clusters slightly
    # as a group, so close endpoints remain visible without crossing leaders.
    labels = sorted(labels)
    n = len(labels)
    groups = []
    for j,(y,*_) in enumerate(labels):
        groups.append((y-j*gap, 1))
        while len(groups) >= 2 and groups[-1][0] < groups[-2][0]:
            y2,n2 = groups.pop()
            y1,n1 = groups.pop()
            groups.append(((y1*n1+y2*n2)/(n1+n2), n1+n2))
    pos = [min(high-(n-1)*gap, max(low, y)) for y,m in groups for _ in range(m)]
    return [(item, pos[j]+j*gap) for j,item in enumerate(labels)]


def render(root=ROOT):
    values, original = load(root/"layers.csv")
    sphere = isotropic_share()
    w,h = 1880,1220
    image = Image.new("RGB", (w*SCALE,h*SCALE), "white")
    draw = ImageDraw.Draw(image)

    def text(x,y,label,kind="body",size=22,color=INK,align="l",max_width=None):
        f=font(kind,size)
        length=f.getlength(label)
        offset={"l":0,"c":.5,"r":1}[align]*length
        px=round(x*SCALE-offset)
        _,top,_,bottom=f.getbbox(label)
        assert px>=0 and px+length<=w*SCALE, label
        if max_width is not None:
            assert length<=SCALE*max_width, (label,length/SCALE,max_width)
        draw.text((px, round(y*SCALE-.5*(top+bottom))), label,font=f,fill=color)

    def rect(x,y,width,height,fill):
        draw.rectangle((round(x*SCALE),round(y*SCALE),round((x+width)*SCALE)-1,
                        round((y+height)*SCALE)-1),fill=fill)

    def line(points,fill,width=1.5):
        draw.line([(round(x*SCALE),round(y*SCALE)) for x,y in points],
                  fill=fill,width=round(width*SCALE),joint="curve")

    def dot(x,y,r,color,inner=None):
        draw.ellipse(((x-r)*SCALE,(y-r)*SCALE,(x+r)*SCALE,(y+r)*SCALE),fill=color)
        if inner:
            dot(x,y,r-2,inner)

    rect(38,14,w-76,6,TEAL)
    text(38,63,"0.1B Partial RoPE  ·  训练中 NoPE 的内积份额","title",41)
    text(w-38,65,"SWA 层   /   每层 12 个查询头   /   窗口距离 0–512","body",24,SUB,"r")
    text(38,119,"每个头内 96 维未旋转、32 维旋转。先分别求两块内积的绝对值，再对所有可见位置对及各头汇总。","body",24,SUB)

    left, right, top, bottom = 116, 1500, 224, 680
    text(38,171,"NoPE 份额","title",25)
    text(right,171,"作业 47172    ·    seed 42    ·    步数按实际间隔绘制","body",22,SUB,"r")
    text(1841,171,"轨迹终点与参考线","title",23,SUB,"r")
    xx=lambda step: left+(right-left)*step/3815
    yy=lambda share: bottom-(bottom-top)*share
    for i in range(0,101,10):
        y=yy(i/100)
        rect(left,y,right-left,1.5 if i in (0,100) else 1,GRID)
        text(left-19,y,f"{i}%","digit",21,SUB,"r")
    for step in (*range(0,3601,400),3815):
        x=xx(step)
        rect(x,top,1,bottom-top,"#edf1f5")
        text(x,bottom+25,str(step),"digit",20,SUB,"c")
    text((left+right)/2,746,"训练步数","body",22,SUB,"c")
    labels=[]
    for key,ref,title,col,interval,length in [
            (10,.75,"维数比例",GRAY,25,16),(11,sphere,"随机球面",SUB,11,4)]:
        y=yy(ref)
        for x in range(left,right,interval):rect(x,y-1,min(length,right-x),2.2,col)
        labels.append((y,key,title,col,f"{ref:.2%}"))
    for layer in LAYERS:
        col=COLORS[layer]
        points=[(xx(t),yy(values[layer][t])) for t in STEPS]
        line(points,col,4.25)
        for x,y in points[:-2]:dot(x,y,4.8,col,"white")
        dot(*points[-1],5.4,col)
        labels.append((points[-1][1],layer,f"第 {layer} 层",col,f"{values[layer][3815]:.2%}"))
    for (y,key,label,col,share),ey in separated(labels,top,bottom,44):
        line([(right+5,y),(right+16,y),(right+70,ey),(right+88,ey)],col,1.7)
        text(1602,ey,label,"title",22,col,"l",115)
        text(1841,ey,share,"bold",23,col,"r")

    rect(38,776,w-76,2,GRID)
    text(38,813,"各检查点的 NoPE 份额（%）","title",27)
    text(1841,813,"浅 → 深表示份额从低到高。最右列为原始 baseline 的独立终点。","body",22,SUB,"r")
    start,cw,base_x=142,74,1720
    rect(38,849,start+21*cw-38,44,INK)
    rect(base_x,849,122,44,"#43546d")
    text(90,871,"层 / 步","title",19,"white","c")
    for j,step in enumerate(STEPS):
        text(start+cw*(j+.5),871,str(step),"bold",19,"white","c",cw-5)
    text(base_x+61,871,"原始 3815","title",19,"white","c",120)
    for k,layer in enumerate(LAYERS):
        y=895+45*k
        rect(38,y,start-40,43,"#eef3f7")
        rect(38,y,6,43,COLORS[layer])
        text(93,y+21.5,f"第 {layer} 层","title",21,COLORS[layer],"c")
        for j,step in enumerate(STEPS):
            p=values[layer][step]
            fill=tuple(round(a+(b-a)*p) for a,b in zip((246,249,252),(130,201,194)))
            rect(start+j*cw,y,cw-2,43,fill)
            text(start+cw*(j+.5)-1,y+21.5,f"{p*100:.1f}","bold" if j==20 else "digit",21,INK,"c",cw-5)
        rect(base_x,y,122,43,"#e7ecf4")
        text(base_x+61,y+21.5,f"{original[layer]:.1%}","bold",21,INK,"c")
    text(38,1150,"NoPE 份额 = Σ|未旋转内积| / (Σ|未旋转内积| + Σ|旋转内积|)。第 4 层为全局注意力，未纳入局部层比较。","body",21,SUB)
    text(38,1191,f"随机球面参考值 {sphere:.2%} 假设 Q、K 方向独立且均匀。75% 是维数占比，两条参考线均不代表训练收敛目标。","body",21,SUB)
    image.save(root/"trajectory.png",dpi=(192,192))
    print(root/"trajectory.png", image.size)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",default=ROOT,type=Path)
    render(parser.parse_args().root)
