"""Render the 12-head, eight-window frequency tables using visible observations.

Run python3 -B layer_tables.py [--root DIR] [--layer 1] on macOS.
"""
import argparse
import csv
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
WINDOWS = (128, 256, 384, 512, 768, 1024, 1536, 2048)
THETA = tuple(100000.**(-i/16) for i in range(16))
INK, SUB, PAPER, GRID = "#152f45", "#425d6e", "#ffffff", "#cbdae3"
TEAL, PALE, BAR = "#006b61", "#e1f4ee", "#b0ddda"
FONTS = {"cn": ("Hiragino Sans GB", 0), "title": ("Hiragino Sans GB", 2),
         "num": ("Menlo", 0), "bold": ("Menlo", 1)}


def number(s):
    return None if (s or "").strip().lower() in ("", "nan", "na", "none", "null") else float(s)


def load(path):
    data, pairs = defaultdict(dict), {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["sample"] != "visible":
                continue
            w, l, h, i = (int(row[k]) for k in ("window", "layer", "head", "i"))
            c, a, rho = (number(row[k]) for k in ("C", "a", "rho"))
            if c is None:
                continue
            key = (l,h,w)
            n = int(row["n_pairs"])
            if not (w in WINDOWS and 1 <= l <= 6 and 0 <= h < 12 and int(row["kv_head"]) == h//3
                    and 0 <= i < 16 and i not in data[key] and n > 0
                    and pairs.setdefault((l,w),n) == n
                    and math.isclose(float(row["theta"]), THETA[i], rel_tol=1e-6)
                    and 0 <= c < math.inf and ((a is None) == (c == 0))
                    and (a is None or 0 < a <= math.tau/THETA[i]*1.000001)
                    and (0 <= rho <= 1.000001 if rho is not None else c == 0)):
                raise ValueError(f"Invalid or duplicate frequency for {key} at index {i}")
            data[key][i] = (c,a,rho)
    return data,pairs


def fmt(value, digits=6, limit=11):
    if value is None:
        return "NA"
    if not value:
        return "0"
    n = max(0,digits-1-math.floor(math.log10(abs(value))))
    text = f"{value:.{n}f}"
    return text if len(text) <= limit else f"{value:.{digits-1}e}"


@lru_cache(maxsize=64)
def font(style, size):
    name,index = FONTS[style]
    return ImageFont.truetype("/System/Library/Fonts/"+name+".ttc",size,index=index)


def render(data, pairs, layer, dest):
    pad, gap_x, gap_y, left, group = 55, 56, 42, 282, 457
    title_h, col_h, rh, header, footer = 58, 44, 37, 355, 126
    panel_w = left+8*group
    panel_h = title_h+col_h+16*rh
    width = 2*pad+2*panel_w+gap_x
    height = header+6*panel_h+5*gap_y+footer
    image = Image.new("RGB",(width,height),PAPER)
    g = ImageDraw.Draw(image)

    def text(x,y,s,kind="cn",size=26,color=INK,align="l",limit=None):
        s = str(s)
        face = font(kind,size)
        while limit and face.getlength(s)>limit and size>17:
            size-=1
            face=font(kind,size)
        length=math.ceil(face.getlength(s))
        x -= {"l":0, "r":length, "c":length//2}[align]
        if x<0 or x+length>width or (limit and length>limit):
            raise ValueError(f"Label too wide: {s}")
        _,a,_,b=face.getbbox("0" if kind in ("num","bold") else "国")
        g.text((x,y-(a+b)//2),s,font=face,fill=color)

    def box(x,y,w,h,color):
        if w>0 and h>0:
            g.rectangle((x,y,x+w-1,y+h-1),fill=color)

    right=width-pad
    complete=sum(all(len(data.get((layer,h,w),{}))==16 for h in range(12)) for w in WINDOWS)
    box(pad,22,width-2*pad,10,TEAL)
    text(pad,88,"0.1B    /    Partial RoPE    /    逐头频率表","title",37,TEAL)
    text(pad,170,f"第 {layer} 层    " + ("全局注意力   Global" if layer==4 else "局部注意力   SWA"),"title",66)
    text(pad+1450,91,"θᵢ = 100000^(−i/16)      (i, i+16)","bold",39)
    text(pad+1450,165,"每头 16 对旋转维度。θ 的单位为弧度 / token。","cn",35,SUB)
    text(pad+2920,91,"C 为合成振幅，a 为最小严格正峰位（token），ρ 为相位一致性。","title",36)
    text(pad+2920,165,"深绿色标出各窗口的最大 C，浅色条的长度正比于 C 的平方根。","cn",34,SUB)
    text(pad+5080,91,"验证集实际可见位置对   /   visible","title",36,TEAL)
    text(pad+5080,165,"W 标明训练时的局部窗口。本层始终使用文段内的全局因果掩码。" if layer==4 else
         "W 为最大相对距离。每个查询位置最多看到 W + 1 个位置，含当前位置。","cn",34,SUB)
    text(right,91,f"{complete} / 8 个窗口测齐","title",38,TEAL,"r")
    text(right,165,"下表列出每头的位置对数量","cn",33,SUB,"r")

    for j,w in enumerate(WINDOWS):
        a=pad+(width-2*pad)*j//8
        b=pad+(width-2*pad)*(j+1)//8
        box(a,229,b-a-5,88,PALE if w==512 else "#eef3f7")
        text(a+26,272,f"W = {w}","bold",33,TEAL if w==512 else INK)
        if (layer,w) in pairs:
            text(b-33,272,f"{pairs[layer,w]:,} 对","title",33,SUB,"r")

    ends=(160,324,457)
    for head in range(12):
        x=pad+(head%2)*(panel_w+gap_x)
        y=header+(head//2)*(panel_h+gap_y)
        box(x,y,left,title_h,INK)
        text(x+left//2,y+title_h//2,f"Q{head:02} / KV{head//3}","bold",33,PAPER,"c")
        box(x,y+title_h,left,col_h,"#e9f0f4")
        for dx,label in ((55,"i"),(left-15,"θᵢ")):
            text(x+dx,y+title_h+col_h//2,label,"bold",26,SUB,"r")
        base=y+title_h+col_h
        for i in range(16):
            yy=base+rh*i
            box(x,yy,panel_w,rh,"#f5f8fa" if i%2 else PAPER)
            text(x+55,yy+rh//2,i,"num",25,SUB,"r")
            text(x+left-15,yy+rh//2,fmt(THETA[i],7,13),"num",25,SUB,"r",199)
        groups=[data.get((layer,head,w),{}) for w in WINDOWS]
        scale=max((v[0] for obs in groups for v in obs.values()),default=0)
        for j,(w,obs) in enumerate(zip(WINDOWS,groups)):
            start=x+left+j*group
            peak=max(range(16),key=lambda i:obs[i][0]) if len(obs)==16 else None
            shade=TEAL if w==512 else "#234963" if j%2 else "#2c5671"
            box(start,y,group-1,title_h,shade)
            text(start+15,y+title_h//2,f"W = {w}","bold",27,PAPER)
            if peak is not None:
                text(start+group-15,y+title_h//2,f"最大 C 在 i = {peak}","title",24,PAPER,"r",224)
            box(start,y+title_h,group,col_h,PALE if w==512 else "#e9f0f4")
            for label,edge in zip(("Cᵢ","aᵢ","ρᵢ"),ends):
                text(start+edge-12,y+title_h+col_h//2,label,"bold",25,TEAL if w==512 else INK,"r")
            box(start,y+title_h,2,panel_h-title_h,GRID)
            for i,(c,a,rho) in obs.items():
                yy=base+rh*i
                strongest=i==peak
                if strongest:
                    box(start+2,yy,group-2,rh,PALE)
                    box(start+3,yy+1,ends[0]-4,rh-2,TEAL)
                elif scale:
                    box(start+4,yy+3,round((ends[0]-8)*math.sqrt(c/scale)),rh-6,BAR)
                for k,(v,edge) in enumerate(zip((c,a,rho),ends)):
                    highlight=strongest and k==0
                    available=edge-(ends[k-1] if k else 0)-23
                    text(start+edge-12,yy+rh//2,fmt(v,5 if k==2 else 6,10),
                         "bold" if highlight else "num",24,
                         PAPER if highlight else SUB if k==2 else INK,"r",available)
        for i in range(0,17,4):
            box(x,base+rh*i,panel_w,1 if i<16 else 2,GRID)
    y=height-footer
    text(pad,y+47,"C 和 a 由平均余弦与正弦系数合成。C 与 a 显示 6 位有效数字，ρ 显示 5 位。未定义时记作 NA。","cn",32,SUB)
    text(pad,y+94,"浅色条以同一头跨八个窗口的最大振幅为基准。窗口测齐 16 个频率后才标记峰值，空白表示缺少数据。","cn",31,SUB)
    text(right,y+66,"W = 512    /    四卡 Partial 47172 对照","title",33,TEAL,"r")
    image.save(dest,dpi=(220,220),compress_level=5)
    image.close()
    print(dest,width,height,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--layer",type=int,choices=range(1,7))
    args=parser.parse_args()
    data,counts=load(args.root/"frequencies.csv")
    dest=args.root/"figures"
    dest.mkdir(exist_ok=True)
    for layer in [args.layer] if args.layer else range(1,7):
        render(data,counts,layer,dest/f"layer_{layer}.png")
