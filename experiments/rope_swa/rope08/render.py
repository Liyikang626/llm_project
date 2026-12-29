#!/usr/bin/env python3
"""Task 4 · 0.8B Partial RoPE. Render all 24 query heads on a page per layer.

python3 -B render.py                         # figures/layer_01.png to layer_20.png
python3 -B render.py --layer 2               # just the second layer
python3 -B render.py --pair P001 --layer 2   # figures/P001/layer_02.png

Uses NumPy, Pillow and macOS system fonts. Input paths are relative to this script
unless --data is supplied. An explicit --output names the exact output directory.
"""
import argparse
import csv
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
LAYERS, HEADS, N_FREQ, D = 20, 24, 16, 128
THETA = np.array([100000.0 ** (-i / 16) for i in range(N_FREQ)])
INDEX = (LAYERS, HEADS)
COLOR = '#006b61'
PALE, BAR = '#e0f4f0', '#a8ddd3'
INK, SUB, RULE = '#182f42', '#475d70', '#cbd8e1'
PAPER, LIGHT, CLOUD = '#ffffff', '#eaf1f5', '#f5f8fa'
ORANGE, PEACH = '#a1400b', '#ffe6c5'
POS, NEG = (137, 201, 230), (249, 173, 129)


@dataclass
class Scores:
    c: np.ndarray
    a: np.ndarray
    rho: object
    products: np.ndarray
    total: np.ndarray
    counts: np.ndarray
    pair_id: str = ''
    distance: int = 0

    def validate(self):
        if self.c.shape != INDEX+(16,) or self.a.shape != self.c.shape:
            raise ValueError('Incorrect RoPE layout')
        if not (np.isfinite(self.c).all() and (self.c >= 0).all()):
            raise ValueError('A frequency is missing or has an invalid amplitude')
        active = self.c != 0
        valid = (self.a > 0) & (self.a <= math.tau/THETA * (1+1e-7))
        if not np.all(np.where(active, valid, np.isnan(self.a))):
            raise ValueError('Invalid strictly positive peak location')
        if self.rho is not None:
            ok = ((self.rho >= 0) & (self.rho <= 1+1e-8)) | (~active & np.isnan(self.rho))
            if not ok.all():
                raise ValueError('Phase consistency must be in [0,1]')
        if self.products.shape != INDEX+(96,) or not np.isfinite(self.products).all():
            raise ValueError('Missing NoPE coordinate')
        if self.total.shape != INDEX or not np.isfinite(self.total).all():
            raise ValueError('Missing NoPE sum')
        np.testing.assert_allclose(self.products.sum(-1), self.total, rtol=1e-8, atol=1e-8,
                                   err_msg='Inconsistent NoPE sum')
        return self


def optional(x):
    return np.nan if x.lower().strip() in ('', 'na', 'nan') else float(x)


def summary(folder):
    def blank(*dims):
        return np.full(INDEX + dims, np.nan)
    c, a, rho = blank(16), blank(16), blank(16)
    products, total = blank(96), blank()
    counts = np.zeros(LAYERS, dtype=np.int64)
    for name in ('heads', 'rope', 'dims'):
        seen = set()
        with (folder/f'{name}.csv').open(encoding='utf-8-sig', newline='') as src:
            for r in csv.DictReader(src):
                l, h, kv, n = [int(r[f]) for f in ('layer', 'head', 'kv_head', 'n_pairs')]
                if not (r['model']=='partial08' and 1 <= l <= LAYERS and 0 <= h < HEADS
                        and kv == h//6 and n > 0 and counts[l-1] in (0,n)):
                    raise ValueError(f'Invalid head metadata in {name}.csv L{l} H{h}')
                k = (l-1,h)
                counts[l-1] = n
                if name=='heads':
                    total[k] = float(r['nope_sum'])
                elif name=='rope':
                    i = int(r['i'])
                    if not (0 <= i < N_FREQ and math.isclose(float(r['theta']), THETA[i], rel_tol=1e-7)):
                        raise ValueError(f'Invalid frequency at L{l} H{h} i={i}')
                    k += (i,)
                    c[k], a[k], rho[k] = float(r['C']), optional(r['a']), optional(r['rho'])
                else:
                    j = int(r['j'])
                    if not 32 <= j < D or r.get('group','nope') != 'nope':
                        raise ValueError(f'Unexpected unrotated coordinate {j}')
                    k += (j-32,)
                    products[k] = float(r['mean_qk'])
                if k in seen:
                    raise ValueError(f'Duplicate measurement in {name}.csv at {k}')
                seen.add(k)
    return Scores(c,a,rho,products,total,counts).validate()


def fixed(folder, pair_id):
    with np.load(folder/'fixed.npz',allow_pickle=False) as arr:
        ids = arr['pair_id'].astype(str).tolist()
        if not re.fullmatch(r'P[0-9]+',pair_id) or ids.count(pair_id) != 1:
            raise ValueError(f'Unknown or duplicate token pair {pair_id}')
        p = ids.index(pair_id)
        dist = float(arr['distance'][p])
        if not dist.is_integer() or not 0 <= dist <= 512:
            raise ValueError('Expected an integer distance in [0,512]')
        np.testing.assert_allclose(arr['theta'], THETA, rtol=1e-7, atol=0)
        c, a, qk, total = [arr[key][p].astype(float,copy=True) for key in ('C','a','qk','nope_sum')]
        if qk.shape != INDEX+(128,) or not np.isnan(qk[...,:32]).all():
            raise ValueError('Expected rotated coordinates to be masked')
    return Scores(c,a,None,qk[...,32:],total,np.ones(LAYERS,int),pair_id,int(dist)).validate()


@lru_cache(maxsize=64)
def font(face, size):
    filename, index = {
        'cn': ('Hiragino Sans GB.ttc',0), 'bold': ('Hiragino Sans GB.ttc',2),
        'mono': ('Menlo.ttc',0), 'strong': ('Menlo.ttc',1), 'title': ('Avenir Next.ttc',0)
    }[face]
    return ImageFont.truetype('/System/Library/Fonts/'+filename, size, index=index)


def number(x, digits=6, limit=12):
    if not math.isfinite(x):
        return 'NA'
    if not x:
        return '0'
    places = max(0, digits-1-math.floor(math.log10(abs(x))))
    v = f'{x:.{places}f}'
    return v if len(v) <= limit else f'{x:.{digits-1}e}'


def tint(value, scale):
    if not scale:
        return PAPER
    amount = math.sqrt(abs(value)/scale)
    return tuple(round(255-amount*(255-v)) for v in (POS if value > 0 else NEG))


# Each horizontal band uses exactly the six queries mapped to one KV head.
PAD, GX, GY, PANEL = 56, 34, 38, 1088
NAME, ROPE_HDR, ROW, GAP, NOPE_NAME, NOPE_HDR = 62, 46, 37, 10, 49, 40
BLOCK = NAME+ROPE_HDR+16*ROW+GAP+NOPE_NAME+NOPE_HDR+24*ROW
TOP, FOOT = 432, 150
W, H = 2*PAD+6*PANEL+5*GX, TOP+4*BLOCK+3*GY+FOOT


def render(data, layer, dest):
    page = Image.new('RGB',(W,H),PAPER)
    draw = ImageDraw.Draw(page)
    local = layer%4 != 0
    pair = bool(data.pair_id)
    li = layer-1
    cmax, vmax = data.c.max(), np.abs(data.products).max()
    peaks = data.c[li].argmax(axis=1)
    phist = np.bincount(peaks,minlength=N_FREQ)

    def rect(x,y,w,h,color):
        if w>0 and h>0:
            draw.rectangle((x,y,x+w-1,y+h-1),fill=color)

    def label(x,y,content,face='cn',size=29,fill=INK,align='l',width=None):
        f = font(face,size)
        length = math.ceil(f.getlength(content))
        while width and length > width and size>19:
            size -= 1
            f=font(face,size)
            length=math.ceil(f.getlength(content))
        if width and length > width:
            raise ValueError(f'Cell overflow: {content}')
        x -= length if align=='r' else length//2 if align=='c' else 0
        _,y0,_,y1 = f.getbbox('国' if face in ('cn','bold') else '0')
        draw.text((x,y-(y0+y1)//2),content,font=f,fill=fill)

    right = W-PAD
    # Heading, sample count and histogram of which frequency wins each head.
    start, middle, end = [PAD+col*(PANEL+GX) for col in (0,2,4)]
    section = 2*PANEL+GX
    rect(PAD,27,W-2*PAD,10,COLOR)
    scope = '固定位置对  '+data.pair_id if pair else '验证集可见位置对汇总'
    label(start,89,'0.8B   /   Partial RoPE   /   '+scope,'bold',38,COLOR)
    layer_type = '局部注意力  SWA 512' if local else '全局注意力'
    label(start,177,f'第 {layer} 层    /    {layer_type}    /    24 个查询头','bold',63,width=section-30)
    span = '同一文段内，含自身及最多 512 个历史位置' if local else '同一文段内，含自身及全部历史位置'
    label(middle,89,span,'cn',37,SUB)
    count = (f'相对距离  {data.distance} token' if pair else
             f'每个头  {data.counts[li]:,}  对')
    label(middle,177,count,'bold',54)
    label(middle+1030,177,f'最大 C 位于 i=7   {phist[7]} / 24 个头','bold',45,ORANGE,width=section-1040)
    label(end,78,'各频率取得头内最大振幅的次数','bold',34)
    label(right,78,f'i=7 在本层 24 个头的平均振幅     {number(data.c[li,:,7].mean())}',
          'bold',33,COLOR,'r',section//2)
    label(end,136,'频率 i','bold',29,SUB)
    label(end,193,'头数','bold',29,SUB)
    for i,n in enumerate(phist):
        x = end+138+(section-138)*i//16
        dx = end+138+(section-138)*(i+1)//16-x
        rect(x,111,dx-3,50,PEACH if i==7 else LIGHT)
        label(x+dx//2,136,str(i),'strong',28,ORANGE if i==7 else SUB,'c')
        rect(x,164,dx-3,57,COLOR if n==phist.max() else PALE if n else CLOUD)
        label(x+dx//2,193,str(n),'strong',32,PAPER if n==phist.max() else INK if n else SUB,'c')

    rect(PAD,252,W-2*PAD,142,LIGHT)
    label(start+22,295,'θᵢ = 100000^(−i/16)      (i, i+16)      i = 0 … 15','strong',34,INK)
    label(start+22,355,'RoPE 旋转 32 维。角频率单位为弧度 / token。头和维度从 0 开始编号。','cn',31,SUB)
    label(middle+22,295,('C 为振幅。a 为最小严格正峰位，单位为 token。' if pair else
          'C 和 a 由平均正余弦系数合成。a 为最小严格正峰位，单位为 token。ρ 表示相位一致性。'),
          'bold',32,INK,width=section-44)
    rect(middle+22,335,44,36,PEACH)
    rect(middle+22,335,6,36,ORANGE)
    label(middle+80,355,'i = 7','mono',29,ORANGE)
    rect(middle+238,335,44,36,COLOR)
    label(middle+300,355,'头内最大振幅。振幅条长度正比于振幅的平方根，振幅为零时 a 无定义。','cn',30,SUB)
    metric = 'qⱼkⱼ' if pair else 'E[qⱼkⱼ]'
    label(end+22,295,'NoPE 的 96 维逐项列出。j 为原始坐标。' + ('数值为单对乘积。' if pair else '数值为带符号乘积的均值。'),
          'bold',32)
    rect(end+22,335,44,36,POS)
    label(end+80,355,'正值','cn',30,SUB)
    rect(end+216,335,44,36,NEG)
    label(end+274,355,'负值','cn',30,SUB)
    label(end+420,355,'底色深度正比于绝对值的平方根。','cn',30,SUB)

    def rotary(x,y,h):
        k=(li,h)
        peak=int(peaks[h])
        rect(x,y,PANEL,NAME,INK)
        label(x+17,y+NAME//2,f'Q {h:02d}    /    KV {h//6}','title',37,PAPER)
        label(x+PANEL-18,y+NAME//2,f'最大 C   i = {peak}','bold',31,PAPER,'r')
        y+=NAME
        edges = [0,74,344,716,1088] if pair else [0,74,344,626,886,1088]
        hdr = ['i','θᵢ','Cᵢ','aᵢ']+([] if pair else ['ρᵢ'])
        rect(x,y,344,ROPE_HDR,LIGHT)
        rect(x+344,y,PANEL-344,ROPE_HDR,PALE)
        for j,item in enumerate(hdr):
            label(x+edges[j+1]-15,y+ROPE_HDR//2,item,'strong',28,SUB if j<2 else COLOR,'r')
        y+=ROPE_HDR
        for i,theta in enumerate(THETA):
            yy = y+i*ROW
            if i%2:
                rect(x,yy,PANEL,ROW,CLOUD)
            if i%4==0:
                rect(x,yy,PANEL,1,RULE)
            if i==7:
                rect(x,yy,74,ROW,PEACH)
                rect(x,yy,7,ROW,ORANGE)
            c = data.c[k][i]
            cy = yy+ROW//2
            label(x+59,cy,str(i),'strong' if i==7 else 'mono',26,ORANGE if i==7 else SUB,'r')
            label(x+edges[2]-15,cy,number(theta),'mono',26,SUB,'r')
            amp_width=edges[3]-edges[2]
            if cmax>0:
                rect(x+edges[2]+5,yy+3,round((amp_width-10)*math.sqrt(c/cmax)),ROW-6,BAR)
            if i==peak:
                rect(x+edges[2],yy,6,ROW,COLOR)
            rect(x+edges[2]-1,yy,1,ROW,RULE)
            label(x+edges[3]-15,cy,number(c),'strong' if i==peak else 'mono',26,
                  COLOR if i==peak else INK,'r',amp_width-30)
            label(x+edges[4]-15,cy,number(data.a[k][i]),'mono',26,INK,'r',edges[4]-edges[3]-25)
            if not pair:
                label(x+edges[5]-15,cy,number(data.rho[k][i],5,11),'mono',26,SUB,'r',edges[5]-edges[4]-25)
        y+=ROW*16
        rect(x,y,PANEL,2,RULE)
        return y+GAP

    def unrotated(x,y,h):
        rect(x,y,PANEL,NOPE_NAME,'#e5edf2')
        label(x+14,y+NOPE_NAME//2,'NoPE    /    96 维','bold',28)
        label(x+PANEL-14,y+NOPE_NAME//2,'∑ = '+number(data.total[li,h]),'strong',28,COLOR,'r')
        y+=NOPE_NAME
        block = PANEL//4
        for col in range(4):
            bx = x+block*col
            rect(bx,y,74,NOPE_HDR,LIGHT)
            rect(bx+74,y,block-74,NOPE_HDR,PALE)
            label(bx+62,y+NOPE_HDR//2,'j','strong',25,SUB,'r')
            label(bx+block-11,y+NOPE_HDR//2,metric,'strong',25,COLOR,'r')
            for r in range(24):
                pos=col*24+r
                value=data.products[li,h,pos]
                yy=y+NOPE_HDR+ROW*r
                rect(bx,yy,74,ROW,LIGHT if r%2==0 else CLOUD)
                rect(bx+74,yy+1,block-75,ROW-1,tint(value,vmax))
                label(bx+62,yy+ROW//2,str(32+pos),'mono',26,SUB,'r')
                label(bx+block-11,yy+ROW//2,number(value,5,11),'mono',26,INK,'r',block-92)
                if r%4==0:
                    rect(bx,yy,block,1,RULE)
            if col:
                rect(bx,y,2,NOPE_HDR+ROW*24,RULE)
        y+=NOPE_HDR+ROW*24
        rect(x,y,PANEL,2,RULE)
        return y

    for h in range(HEADS):
        x = PAD+(h%6)*(PANEL+GX)
        y = TOP+(h//6)*(BLOCK+GY)
        if unrotated(x,rotary(x,y,h),h) != y+BLOCK:
            raise RuntimeError('Head panel height mismatch')
    y=H-FOOT
    label(PAD,y+51,'每行 6 个查询头共享 1 个 KV 头。频率振幅和 NoPE 数值均未除以 √128。','bold',31)
    label(PAD,y+104,'振幅条和逐维乘积的色阶在同一组样本的 20 层间保持一致。最大振幅并列时取较小的频率编号。','cn',30,SUB)
    label(right,y+51,'C max   '+number(cmax),'strong',29,INK,'r')
    label(right,y+104,'|'+metric+'| max   '+number(vmax),'mono',28,SUB,'r')
    page.save(dest,format='PNG',compress_level=5,dpi=(220,220))
    page.close()
    print(f'{dest}   {W} × {H}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data',type=Path,default=ROOT/'data')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--layer',type=int,choices=range(1,LAYERS+1))
    parser.add_argument('--pair',help='Fixed token pair, e.g. P001')
    args=parser.parse_args()
    data=fixed(args.data,args.pair) if args.pair else summary(args.data)
    out=args.output or ROOT/'figures'/data.pair_id
    out.mkdir(parents=True,exist_ok=True)
    for layer in ([args.layer] if args.layer else range(1,LAYERS+1)):
        render(data,layer,out/f'layer_{layer:02d}.png')


if __name__=='__main__':
    main()
