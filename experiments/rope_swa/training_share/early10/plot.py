"""Plot layers.csv for the early 0.1B runs. Use --root DIR to change input/output."""
from __future__ import annotations

import argparse
import csv
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
LAYERS = (1, 2, 3, 5, 6)
COLORS = {1: "#2760a2", 2: "#cc6812", 3: "#7b47a6", 5: "#008575", 6: "#bf3a5e"}
INK, SUB, GRID, TEAL = "#152e43", "#425d72", "#dce5eb", "#00695f"
SCALE = 2
FONTS = {
    "body": ("Hiragino Sans GB.ttc", 0), "title": ("Hiragino Sans GB.ttc", 2),
    "digit": ("Menlo.ttc", 0), "bold": ("Menlo.ttc", 1),
}


def load(path):
    data = {label: {layer: {} for layer in LAYERS} for label in ("replay", "original47172")}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            l, t, tag = int(row["layer"]), int(row["step"]), row["run"]
            if l not in LAYERS or tag not in data or not 0 <= t <= 400:
                continue
            value = float(row["nope_share"])
            if not 0 <= value <= 1 or t in data[tag][l]:
                raise ValueError(f"Invalid or duplicated share: {tag} L{l} {t}")
            data[tag][l][t] = value
    data = {tag: values for tag,values in data.items() if any(values.values())}
    for tag,values in data.items():
        steps = set(values[1])
        if not {0,400}.issubset(steps) or any(set(t) != steps for t in values.values()):
            raise ValueError(f"Incomplete SWA layers or endpoints for {tag}")
    if not data:
        raise ValueError("No replay or original47172 data found.")
    return data


@lru_cache(maxsize=48)
def font(kind, size):
    name, idx = FONTS[kind]
    return ImageFont.truetype(str(Path("/System/Library/Fonts")/name), round(size*SCALE), index=idx)


def separate(entries, low, high, gap):
    entries = sorted(entries)
    groups = []
    for j,(y,*_) in enumerate(entries):
        groups.append((y-j*gap, 1))
        while len(groups)>1 and groups[-1][0] < groups[-2][0]:
            y2,n2 = groups.pop()
            y1,n1 = groups.pop()
            groups.append(((y1*n1+y2*n2)/(n1+n2),n1+n2))
    slots = [max(low,min(high-(len(entries)-1)*gap,y)) for y,n in groups for _ in range(n)]
    return [(item,slots[i]+i*gap) for i,item in enumerate(entries)]


def render(root=ROOT):
    data = load(root/"layers.csv")
    replay = "replay" in data
    primary = data["replay" if replay else "original47172"]
    available = sorted(primary[1])
    original = data.get("original47172")
    compare = replay and original is not None
    regular = set(range(0,401,10)) <= set(available)
    run_label = "seed 42 复跑" if replay else "作业 47172"
    xextra = "每 10 步测量" if regular else "仅显示已保存的检查点"
    h, w = 1488, 1880
    image = Image.new("RGB",(w*SCALE,h*SCALE),"white")
    draw = ImageDraw.Draw(image)

    def text(x,y,txt,kind="body",size=22,color=INK,align="l",max_w=None):
        f=font(kind,size)
        width=f.getlength(txt)
        px=round(x*SCALE-width*{"l":0,"r":1,"c":.5}[align])
        _,t,_,b=f.getbbox(txt)
        assert px>=0 and px+width<=w*SCALE and (max_w is None or width<=max_w*SCALE), txt
        draw.text((px,round(y*SCALE-(t+b)/2)),txt,font=f,fill=color)

    def box(x,y,width,height,fill):
        draw.rectangle((round(x*SCALE),round(y*SCALE),round((x+width)*SCALE)-1,
                        round((y+height)*SCALE)-1), fill=fill)

    def line(points,color,width=1.5):
        draw.line([(round(SCALE*x),round(SCALE*y)) for x,y in points],
                  fill=color,width=round(SCALE*width),joint="curve")

    def dot(x,y,r,col,hollow):
        draw.ellipse(((x-r)*SCALE,(y-r)*SCALE,(x+r)*SCALE,(y+r)*SCALE),fill=col)
        if hollow:dot(x,y,r-2.1,"white",False)

    def chart(left,top,right,bottom,end,small=False):
        steps=[t for t in available if t<=end]
        values=[100*primary[l][t] for t in steps for l in LAYERS]
        if small:
            # Zoom to a useful range, with a nonzero minimum only in the detail chart.
            span=max(values)-min(values)
            tick=next(x for x in (.2,.5,1,2,2.5,5,10,20,25) if 6*x>=span)
            lo=max(0,tick*math.floor((min(values)-tick*.2)/tick))
            hi=min(100,tick*math.ceil((max(values)+tick*.2)/tick))
            xticks=[0,5,10,15,20,25,30,35,40,45,50]
        else:
            lo,hi,tick=0,max(80,math.ceil(max(values)/10)*10),10
            xticks=list(range(0,401,50))
        xx=lambda t:left+(right-left)*t/end
        yy=lambda p:bottom-(bottom-top)*(p-lo)/(hi-lo)
        if not small:
            box(left,top,xx(50)-left,bottom-top,"#ecf7f5")
            text(xx(25),top-22,"前 50 步","title",20,TEAL,"c")
        for i in range(round((hi-lo)/tick)+1):
            y=lo+tick*i
            box(left,yy(y),right-left,1.3,GRID)
            text(left-16,yy(y),f"{y:g}%","digit",19 if small else 21,SUB,"r")
        for t in xticks:
            x=xx(t)
            box(x,top,1,bottom-top,"#dde7ec")
            text(x,bottom+27,str(t),"digit",19 if small else 21,SUB,"c")
        if not small:
            for y in range(top,bottom,12):
                box(xx(382),y,1.6,min(7,bottom-y),"#879cac")
            text(xx(382),top-22,"预热结束 382","body",20,SUB,"c")
        labels=[]
        for l in LAYERS:
            col=COLORS[l]
            pts=[(xx(t),yy(100*primary[l][t])) for t in steps]
            line(pts,col,3.6 if small else 4.4)
            for (x,y),t in zip(pts,steps):
                if not small and t in (1,382) and regular:continue
                dot(x,y,5.6 if small else 4.6,col,t!=steps[-1])
            labels.append((pts[-1][1],l,primary[l][steps[-1]]))
        for (y,l,p),ey in separate(labels,top+3,bottom-3,35 if small else 44):
            col=COLORS[l]
            line([(right+7,y),(right+14,y),(right+(45 if small else 65),ey),
                  (right+(54 if small else 80),ey)],col,1.8)
            text(right+(64 if small else 92),ey,f"第 {l} 层","title",20 if small else 24,col)
            text(right+(238 if small else 310),ey,f"{p:.2%}","bold",20 if small else 24,col,"r")
        text((left+right)/2,bottom+64,"训练步数","body",21,SUB,"c")

    box(38,14,w-76,6,TEAL)
    text(38,67,"0.1B Partial RoPE  ·  训练前 400 步的 NoPE 绝对贡献份额","title",40)
    text(w-38,67,"SWA    /    5 层    /    每层 12 个查询头","body",24,SUB,"r")
    text(38,122,f"{run_label}   ·   {xextra}   ·   曲线连接 {len(available)} 个实测点","body",24,SUB)
    text(w-38,122,"每头 32 维 RoPE + 96 维 NoPE    /    可见距离 0–512 token","body",23,SUB,"r")
    text(w-38,186,"第 400 步","title",23,SUB,"r")
    chart(114,208,1531,735,400)

    box(38,830,w-76,2,GRID)
    text(38,878,"前 50 步放大","title",29)
    text(1015,878,"第 50 步","title",21,SUB,"r")
    box(1056,860,2,497,GRID)
    chart(114,940,777,1291,50,True)
    tab=original if compare else primary
    ts=sorted(tab[1])
    if len(ts)>11:ts=[ts[round(i*(len(ts)-1)/10)] for i in range(11)]
    title="作业 47172 的检查点" if compare else "作业 47172 的观测" if not replay else "复跑检查点节选"
    text(1090,878,title,"title",28)
    text(w-38,878,"NoPE 份额（%）","body",21,SUB,"r")
    x0=1090;cw=131;th=33;ystart=918
    box(x0,ystart,w-38-x0,39,INK)
    text(x0+48,ystart+19.5,"步数","title",20,"white","c")
    for i,l in enumerate(LAYERS):
        x=x0+97+i*cw
        text(x+cw/2,ystart+19.5,f"第 {l} 层","title",20,"white","c")
        box(x,ystart+39,cw-1,4,COLORS[l])
    for j,t in enumerate(ts):
        y=ystart+44+th*j
        box(x0,y,96,th-1,"#e8eff4")
        text(x0+48,y+th/2,str(t),"bold",19,SUB,"c")
        for i,l in enumerate(LAYERS):
            x=x0+97+i*cw
            p=tab[l][t]
            box(x,y,cw-1,th-1,"#eff5f8" if j%2==0 else "#fafbfc")
            text(x+cw/2,y+th/2,f"{p*100:.2f}","digit",20,INK,"c")
    if compare:
        common=sorted(set(original[1]) & set(available))
        if common:
            gap=100*max(abs(original[l][s]-primary[l][s]) for s in common for l in LAYERS)
            value="< 0.001" if gap<.001 else f"{gap:.3f}"
            text(1090,1352,f"在 {len(common)} 个共同检查点，逐层最大差异 {value} 个百分点。","body",20,SUB,max_w=755)
    box(38,1386,w-76,2,GRID)
    text(38,1419,"NoPE 份额 = Σ|未旋转内积| / (Σ|未旋转内积| + Σ|旋转内积|)。各块内部先相加再取绝对值，按可见位置对和查询头汇总。","body",21,SUB)
    caption=("两张曲线图只绘制复跑的检查点。右表来自作业 47172 单独保存的权重。" if compare else
             "曲线仅连接已测量的权重。" if not replay else "两张曲线图与右表均来自复跑权重。")
    text(38,1460,caption+"第 4 层为全局注意力，未计入。","body",21,SUB)
    file=root/"trajectory_0_400.png"
    image.save(file,dpi=(192,192))
    print(file,image.size)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    render(parser.parse_args().root)
