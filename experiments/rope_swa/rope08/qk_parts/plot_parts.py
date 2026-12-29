"""Draw the SWA dot product decomposition from summary.csv and profiles.csv.

Usage: python3 -B plot_parts.py. Requires Python, Pillow and macOS fonts.
"""
from __future__ import annotations
import csv
import math
from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
SCALE = 2
INK, SUB, RULE = "#152e43", "#425d72", "#d8e2e9"
TEAL, BLUE, VIOLET, RUST = "#00695f", "#295d87", "#644699", "#b95513"
PALE = "#d4e5f2"
GROUPS = (("SWA", "全部 SWA 头", "360"), ("top36", "C7 最大的头", "36"),
          ("L07", "第 7 层", "24"), ("L07Q07", "第 7 层 Q07", "1"),
          ("L07Q09", "第 7 层 Q09", "1"))

def load(base):
    with (base / "summary.csv").open(encoding="utf-8-sig") as f:
        stats = {r["group"]:r for r in csv.DictReader(f)}
    with (base / "profiles.csv").open(encoding="utf-8-sig") as f:
        series = {int(r["d"]):r for r in csv.DictReader(f) if r["group"]=="L07Q07"}
    assert sorted(series)==list(range(513))
    for key,_,_ in GROUPS:
        assert all(0<=float(stats[key][field])<=1 for field in ("nope_share","changed_drop_N"))
    curves = {key:[float(series[i]["mean_"+key]) for i in range(513)]
              for key in ("P","X","N","R","S")}
    curves["NP"] = [n+p for n,p in zip(curves["N"],curves["P"])]
    for key,a,b in (("S","R","N"),("R","P","X")):
        assert all(math.isclose(x,y+z,abs_tol=1e-4,rel_tol=1e-5)
                   for x,y,z in zip(curves[key],curves[a],curves[b]))
    return stats,curves

@lru_cache(maxsize=32)
def font(kind,size):
    file,idx={"bold":("Hiragino Sans GB.ttc",2),"body":("Hiragino Sans GB.ttc",0),
              "num":("Menlo.ttc",1),"digit":("Menlo.ttc",0)}[kind]
    return ImageFont.truetype(str(Path("/System/Library/Fonts")/file),size*SCALE,index=idx)

def ticks(values):
    lo,hi=min(0,min(values)),max(0,max(values))
    guess=max((hi-lo)/6,0.01)
    e=10**math.floor(math.log10(guess))
    step=next(s*e for s in (1,1.5,2,2.5,3,4,5,6,8,10) if s*e>=guess)
    return [j*step for j in range(math.floor(lo/step),math.ceil(hi/step)+1)]

def render(base=ROOT):
    stats,c=load(base)
    W,H=1400,1142
    image=Image.new("RGB",(SCALE*W,SCALE*H),"white")
    draw=ImageDraw.Draw(image)
    def label(x,y,s,kind="body",size=21,color=INK,align="l"):
        f=font(kind,size)
        length=f.getlength(s)
        px=x*SCALE-{"l":0,"r":length,"c":length/2}[align]
        _,t,_,b=f.getbbox(s)
        draw.text((round(px),round(y*SCALE-(t+b)/2)),s,font=f,fill=color)
    def rect(x,y,w,h,color):
        if w>0 and h>0:
            draw.rectangle((round(x*SCALE),round(y*SCALE),round((x+w)*SCALE)-1,
                            round((y+h)*SCALE)-1),fill=color)
    def line(points,col,width):
        draw.line([(round(SCALE*x),round(SCALE*y)) for x,y in points],
                  width=round(SCALE*width),fill=col,joint="curve")
    def sample(x,y,col,width,dash=False):
        if dash:
            for j in range(3): rect(x+14*j,y-width/2,10,width,col)
        else: rect(x,y-width/2,38,width,col)
    rect(40,16,1320,5,TEAL)
    label(40,63,"0.8B Partial RoPE  ·  SWA 内积分解","bold",37)
    label(1360,65,"15 个局部层   /   360 个查询头   /   最大距离 512 token","body",22,SUB,"r")
    label(40,115,"将每个位置对的内积拆成 96 维未旋转项 N 与 32 维旋转项 R。两块分别求绝对值，再对位置对与头求和。",size=22,color=SUB)
    rect(40,151,1320,49,"#ebf1f5")
    label(56,175,"统计范围","bold",21)
    label(270,175,"头数","bold",21,INK,"r")
    label(308,175,"NoPE 份额","bold",21,TEAL)
    label(640,175,"Σ|N|  /  (Σ|N| + Σ|R|)","num",20,SUB,"c")
    label(973,175,"RoPE 份额","bold",21,BLUE,"r")
    label(1187,175,"去掉 N 后最高分位置改变率","bold",20,VIOLET,"c")
    for i,(key,title,heads) in enumerate(GROUPS):
        y=229+i*51
        row=stats[key]
        fraction=float(row["nope_share"]); change=float(row["changed_drop_N"])
        if key=="L07Q07":
            rect(40,y-23,1320,46,"#f0f8f7"); rect(40,y-23,5,46,TEAL)
        label(56,y,title,"bold" if key=="L07Q07" else "body",22)
        label(270,y,heads,"digit",21,SUB,"r")
        label(308,y,f"{fraction:.1%}","num",23,TEAL)
        rect(406,y-13,468,26,PALE)
        rect(406,y-13,468*fraction,26,TEAL)
        label(973,y,f"{1-fraction:.1%}","num",23,BLUE,"r")
        rect(1003,y-16,1,32,RULE)
        rect(1036,y-9,206,18,"#eae5f5")
        rect(1036,y-9,206*change,18,VIOLET)
        label(1343,y,f"{change:.1%}","num",23,VIOLET,"r")
    label(40,486,"改变率按至少有两个可见键的查询统计。固定 Q 和 K，把完整内积 S = N + R 的最大值位置与仅用 R 时比较。",size=20,color=SUB)
    rect(40,518,1320,2,RULE)
    label(40,563,"第 7 层 Q07  ·  各距离的平均内积","bold",30)
    err=float(stats["L07Q07"]["relerr_NP"])
    label(1360,564,f"用 N + P 近似 S 的逐对相对均方根误差   {err:.1%}","bold",21,RUST,"r")
    for x,key,col,weight,title in ((45,"S",INK,4,"S  完整内积"),(272,"N",TEAL,3,"N  未旋转项"),
                                  (512,"P",RUST,3,"P  第 7 号频率项"),(793,"X",VIOLET,2.5,"X  其余 15 项之和"),
                                  (1112,"NP",BLUE,3,"N + P  近似值")):
        sample(x,620,col,weight,key=="NP")
        label(x+49,620,title,"bold",20,col)
    xs,xe,yt,yb=115,1335,668,978
    marks=ticks([v for k in ("P","X","N","S","NP") for v in c[k]])
    def xx(i): return xs+(xe-xs)*i/512
    def yy(value): return yb-(yb-yt)*(value-marks[0])/(marks[-1]-marks[0])
    for val in marks:
        y=yy(val)
        rect(xs,y,xe-xs,1.8 if val==0 else 1,"#97aab9" if val==0 else RULE)
        label(xs-19,y,f"{val:g}","digit",19,SUB,"r")
    for i in range(0,513,64):
        x=xx(i)
        rect(x,yt,1,yb-yt,"#e4eaef")
        label(x,yb+23,str(i),"digit",19,SUB,"c")
    for key,col,weight in (("X",VIOLET,2.5),("N",TEAL,3),("P",RUST,3),("S",INK,4),("NP",BLUE,3)):
        pts=[(xx(d),yy(v)) for d,v in enumerate(c[key])]
        if key=="NP":
            for i in range(0,512,8): line(pts[i:i+6],col,weight)
        else: line(pts,col,weight)
    label((xs+xe)/2,1040,"查询与键的距离（token）","body",20,SUB,"c")
    label(40,1090,"R = P + X，S = N + P + X。P 是 i = 7 平面在实际距离上的内积贡献，近似残差为 X。纵轴为缩放前的有符号均值。",size=20,color=SUB)
    label(40,1121,"每头共 195,817,384 对可见位置，按实际距离分别取均值。逐对误差在取均值之前计算。",size=20,color=SUB)
    image.save(base/"parts.png")
    print(base/"parts.png",image.size)

if __name__=="__main__":
    render()
