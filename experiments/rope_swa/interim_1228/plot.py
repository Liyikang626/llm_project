"""Rebuild summary.png from the 3815-step validation log in ../drop78/."""
import csv
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
DS = (128, 64, 32, 16, 8, 4, 2, 1)
INK, SUB, GRID = '#142e42', '#415b6e', '#dbe4ea'
TEAL, BLUE, PURPLE, ORANGE = '#007567', '#295596', '#754499', '#c15316'
W, H = 1800, 1190


@lru_cache(None)
def font(kind, size):
    name, index = {'cn': ('Hiragino Sans GB', 0), 'title': ('Hiragino Sans GB', 2),
                   'num': ('Menlo', 0), 'bold': ('Menlo', 1)}[kind]
    return ImageFont.truetype('/System/Library/Fonts/'+name+'.ttc', 2*size, index=index)


def main():
    with (ROOT.parent/'drop78'/'all_val_loss.csv').open(encoding='utf-8-sig') as f:
        row, = [r for r in csv.DictReader(f) if int(r['step']) == 3815]
    one = {d:float(row[f'i7_d{d}']) for d in DS}
    four = {d:float(row[f'i5678_d{d}']) for d in DS[:4]}
    refs = [('drop78','去掉 7、8 后重训','#99633c'),
            ('partial47172','四卡 Partial 47172',BLUE),
            ('swa16_nope','8 对 + NoPE','#5e7489'),
            ('swa16_alibi','8 对 + ALiBi',PURPLE)]
    values = [*one.values(), *four.values(), *(float(row[k]) for k,_,_ in refs)]
    if not all(1.974 <= v <= 2.04 and math.isfinite(v) for v in values):
        raise ValueError('Check the axis bounds for the revised training logs')
    im = Image.new('RGB', (W*2,H*2), 'white')
    g = ImageDraw.Draw(im)

    def text(x,y,s,k='cn',size=22,col=INK,align='l',limit=None):
        face = font(k,size)
        width = face.getlength(s)
        left = round(2*x-width*{'c':.5,'r':1,'l':0}[align])
        assert left>=0 and left+width<=W*2 and (not limit or width<=2*limit), s
        _,a,_,b = face.getbbox('国' if k in ('cn','title') else '0')
        g.text((left,round(2*y-(a+b)/2)),s,font=face,fill=col)

    def box(x,y,w,h,c):
        g.rectangle((round(x*2),round(y*2),round((x+w)*2)-1,round((y+h)*2)-1), fill=c)

    def line(pts,c,w=1):
        g.line([(round(2*x),round(2*y)) for x,y in pts],fill=c,width=round(2*w),joint='curve')

    def mark(x,y,c,diamond=False,best=False):
        r = 9 if best else 6
        if diamond:
            pts=[(x,y-r-1),(x+r+1,y),(x,y+r+1),(x-r-1,y),(x,y-r-1)]
            g.polygon([(round(2*u),round(2*v)) for u,v in pts],fill=c if best else 'white')
            line(pts,c,3)
        else:
            g.ellipse(((x-r)*2,(y-r)*2,(x+r)*2,(y+r)*2), fill=c if best else 'white',outline=c,width=6)

    box(38,14,W-76,6,TEAL)
    text(38,66,'0.1B 位置编码阶段结果    /    旋转项缩放与验证损失','title',39)
    text(W-38,66,'训练日志    /    第 3815 步','title',25,SUB,'r')
    text(38,124,'局部层只保留 1 对时，√4 的损失最低。保留 4 对时，损失随除数减小而下降，最低测到 √16。','cn',26)
    text(W-38,124,'验证损失越低越好','title',23,TEAL,'r')
    box(38,164,W-76,68,'#eff5f7')
    for x,c,label,diamond in [(70,ORANGE,'1 对    i = 7',False),(417,TEAL,'4 对    i = 5、6、7、8', True)]:
        line([(x,198),(x+56,198)],c,4)
        mark(x+28,198,c,diamond)
        text(x+74,198,label,'title',24,c)
    text(965,198,'实心点为组内最低值','cn',22,SUB)
    text(W-65,198,'虚线为其他模型的终点损失','cn',22,SUB,'r')
    L,R,T,B=148,1170,275,927
    X=lambda d:L+(R-L)*DS.index(d)/7
    Y=lambda v:B-(B-T)*(v-1.974)/.066
    for v in range(198,205):
        y=Y(v/100)
        line([(L,y),(R,y)],GRID)
        text(L-23,y,f'{v/100:.2f}','num',22,SUB,'r')
    for d in DS:
        x=X(d)
        line([(x,T),(x,B)],GRID)
        text(x,B+33,f'√{d}','title',25,INK,'c')
    text((L+R)/2,B+81,'旋转项除数 √d     /     向右减小，旋转项权重增大','cn',23,SUB,'c')
    for j,(k,title,c) in enumerate(refs):
        val=float(row[k])
        y=Y(val)
        ey=768+46*j
        for x in range(L,1203,17):
            line([(x,y),(min(x+10,1203),y)],c,2.3 if k=='partial47172' else 1.9)
        line([(1203,y),(1224,y),(1260,ey),(1276,ey)],c,1.7)
        text(1292,ey,title,'title',22,c)
        text(1753,ey,f'{val:.6f}','bold',23,c,'r')
    for j,(series,c) in enumerate(((one,ORANGE),(four,TEAL))):
        best=min(series,key=series.get)
        line([(X(d),Y(v)) for d,v in series.items()],c,4)
        for d,v in series.items():
            x,y=X(d),Y(v)
            mark(x,y,c,j,d==best)
            dx=37 if d==128 else 42 if d==64 and not j else 0
            dy=32 if (not j and d in (32,4)) or (j and d==16) else -29
            box(x+dx-54,y+dy-13,108,26,'white')
            text(x+dx,y+dy,f'{v:.6f}','bold' if d==best else 'num',21,c,'c')
        y=276+208*j
        box(1278,y,484,181,'#fff3e9' if not j else '#e7f6f1')
        text(1300,y+31,f'{1 if not j else 4} 对    /    已测最低值    √{best}','title',23,c)
        text(1300,y+82,f'{series[best]:.6f}','bold',37,c)
        text(1300,y+133,f'较本组 √128 下降 {series[128]-series[best]:.6f}','cn',22,INK)
        text(1300,y+161,f'比四卡对照高 {series[best]-float(row["partial47172"]):.6f}','cn',20,SUB)
    text(1292,712,'其他配置    /    水平参照','title',24,INK)
    box(38,1043,W-76,2,GRID)
    text(38,1087,'上述局部实验只改第 1、2、3、5、6 层。第 4 层保持原始 Partial，NoPE 内积始终除以 √128。4 对组只测了左侧四档。','cn',22,SUB)
    text(38,1143,'另有全 6 层保留 16 对的 √64、√32、√16 三组实验正在排队，本图未计入。','title',23,TEAL)
    text(W-38,1143,'来源    drop78 / all_val_loss.csv','cn',20,SUB,'r')
    im.save(ROOT/'summary.png',dpi=(192,192))


if __name__=='__main__':
    main()
