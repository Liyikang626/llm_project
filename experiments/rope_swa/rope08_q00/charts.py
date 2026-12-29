"""Rebuild static plots for 0.8B Q00. Run with Python 3 and Pillow on macOS."""
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
from math import ceil, floor, log10, sqrt
import csv
from PIL import Image, ImageFont, ImageDraw

ROOT = Path(__file__).resolve().parent
INK, TEXT, MUTED = '#102f44', '#3d5569', '#586f80'
LOCAL, GLOBAL, PEAK = '#007765', '#465bb6', '#bd4612'
LINE, GRID, REF, LIGHT = '#c4d4de', '#dce7ed', '#7c8b95', '#f3f7fa'
WHITE = '#ffffff'
S = 2
FACES = {'cn': ('Hiragino Sans GB', 0), 'title': ('Hiragino Sans GB', 2),
         'num': ('Menlo', 0), 'bold': ('Menlo', 1)}
LAYERS = tuple(range(1, 21))
WIDE = tuple(l for l in LAYERS if l % 4 == 0)


@lru_cache(100)
def font(face, size):
    name, ix = FACES[face]
    return ImageFont.truetype('/System/Library/Fonts/' + name + '.ttc', S*size, index=ix)


class Figure:
    def __init__(self, w, h):
        self.im = Image.new('RGB', (S*w, S*h), WHITE)
        self.g = ImageDraw.Draw(self.im)
        self.w, self.h = w, h

    def text(self, x, y, s, size=20, c=INK, face='cn', anchor='l', limit=None):
        s = str(s)
        f = font(face, size)
        while limit and f.getlength(s) > S*limit and size > 12:
            size -= 1
            f = font(face, size)
        dx = {'l': 0, 'm': 0.5, 'r': 1}[anchor] * f.getlength(s)
        _, top, _, bottom = f.getbbox('0' if face in ('num', 'bold') else '国')
        self.g.text((round(x*S - dx), round(y*S - (top+bottom)/2)), s, c, font=f)

    def box(self, x, y, u, v, c):
        self.g.rectangle((round(x*S), round(y*S), round(u*S), round(v*S)), fill=c)

    def path(self, pts, c, width=1):
        self.g.line([(round(S*x), round(S*y)) for x, y in pts], fill=c, width=round(S*width), joint='curve')

    def line(self, x, y, u, v, c=GRID, width=1):
        self.path([(x,y), (u,v)], c, width)

    def dashed(self, pts, c=REF, width=2, period=13):
        """Keep all the vertices inside each dash, including the near-zero samples."""
        x0 = pts[0][0]
        for (x,y), (u,v) in zip(pts, pts[1:]):
            for j in range(floor((x-x0)/period), floor((u-x0)/period)+1):
                a = max(x, x0+j*period)
                b = min(u, x0+(j+.64)*period)
                if a < b:
                    self.line(a, y+(v-y)*(a-x)/(u-x), b, y+(v-y)*(b-x)/(u-x), c, width)

    def mark(self, x, y, c, r=5):
        self.g.ellipse(((x-r)*S, (y-r)*S, (x+r)*S, (y+r)*S), fill=c, outline=WHITE, width=S)

    def header(self, title, tag, note):
        self.box(0, 0, self.w, 6, LOCAL)
        self.text(45, 40, '0.8B    /    Partial RoPE    /    ' + tag, 22, LOCAL, 'title')
        self.text(44, 97, title, 45, INK, 'title')
        self.text(46, 154, note, 23, TEXT, limit=self.w-92)

    def save(self, name):
        self.im.save(ROOT/name, dpi=(192,192), compress_level=5)
        self.im.close()
        print(name, flush=True)


def amplitudes():
    amps = defaultdict(dict)
    freqs = {}
    with (ROOT/'data'/'rope.csv').open() as f:
        for row in csv.DictReader(f):
            layer, head, i = (int(row[k]) for k in ('layer','head','i'))
            if head == 0 or (layer == 1 and head < 6):
                assert i not in amps[layer, head]
                amps[layer, head][i] = float(row['C'])
                freqs[i] = float(row['theta'])
    assert len(amps) == 25 and all(len(v) == 16 for v in amps.values())
    largest = max(max(v.values()) for v in amps.values())
    w, cw, x0 = 2280, 118, 226
    fig = Figure(w, 1800)
    fig.header('每个旋转频率的振幅 C', '20 层 Q00    +    第 1 层 Q01–Q05',
               '每行一个查询头，每列一个旋转频率。先对全部可见位置对的余弦、正弦系数分别求均值，再求这两个均值的向量长度。')
    fig.text(46, 207, '头编号', 21, INK, 'title')
    fig.text(46, 246, '角频率 θ', 19, TEXT)
    for i in range(16):
        x = x0 + (i+.5)*cw
        fig.text(x, 206, 'i = '+str(i), 20, INK, 'bold', 'm')
        fig.text(x, 245, format(freqs[i],'.4g'), 17, TEXT, 'num', 'm', cw-4)
    fig.text(2176, 226, '最大项', 20, INK, 'title', 'm')
    fig.line(44, 269, w-44, 269, LINE, 1.5)
    for j,(layer,head) in enumerate([(l,0) for l in LAYERS]+[(1,h) for h in range(1,6)]):
        vals = amps[layer, head]
        win = max(vals, key=vals.get)
        y = 298 + 53*j + (61 if j >= 20 else 0)
        wide = layer in WIDE
        tone = GLOBAL if wide else LOCAL
        if j == 20:
            fig.box(43, y-84, w-43, y-30, LIGHT)
            fig.text(52, y-57, '第 1 层  /  与 Q00 共享 KV0 的另外五个查询头', 22, INK, 'title')
        fig.text(46, y, f'L{layer:02}Q{head:02}', 22, INK, 'bold')
        fig.text(152, y, '全局' if wide else '局部', 19, tone, 'title')
        for i in range(16):
            val = vals[i]
            t = sqrt(val/largest)
            color = tuple(round(a+t*(b-a)) for a,b in zip((245,249,251),(93,188,181)))
            x = x0 + cw*i
            fig.box(x+1, y-25, x+cw-1, y+25, tone if i == win else color)
            fig.text(x+cw/2, y, f'{val:.4g}', 22, WHITE if i == win else INK,
                     'bold' if i == win else 'num','m',cw-5)
        fig.text(2176, y, f'i={win}', 22, tone, 'bold', 'm')
        if wide or j==19:
            fig.line(44,y+26.5,w-44,y+26.5,LINE)
    fig.text(46, 1702, '深底白字标出每行最大振幅。其余单元格共用色标，数值保留至多 4 位有效数字。', 22, TEXT)
    x = 1518
    for k in range(300):
        fig.box(x+k*2,1687,x+2*k+2,1715,tuple(round(a+(k/300)*(b-a)) for a,b in zip((245,249,251),(93,188,181))))
    for v in [0, 4, 16, 36, 60]:
        if v <= largest:
            fig.text(x+600*sqrt(v/largest),1735,v,18,TEXT,'num','m')
    fig.text(46, 1753, 'θ 的单位为弧度 / token。C 未除以 √128，未计入 96 维 NoPE。', 21, MUTED)
    fig.save('amplitudes.png')


def read_distance():
    data = defaultdict(dict)
    with (ROOT/'qk.csv').open() as f:
        for row in csv.DictReader(f):
            if int(row['head']):
                continue
            l, d = int(row['layer']), int(row['d'])
            assert d not in data[l]
            data[l][d] = (float(row['raw']), float(row['pre_raw']), int(float(row['n'])))
    assert set(data) == set(LAYERS)
    out = {}
    for l in LAYERS:
        vals = data[l]
        assert max(vals) >= 512 and set(vals) == set(range(max(vals)+1))
        out[l] = tuple(zip(*(vals[d] for d in range(len(vals)))))
        assert min(out[l][2]) > 0
        if l in WIDE:
            assert out[l][2] == out[WIDE[0]][2]
        else:
            assert len(vals) == 513
    return out


def yaxis(fig, values, left, top, right, bottom):
    low, high = min(values), max(values)
    space = max(high-low, 1e-4)
    base = 10**floor(log10(space/3))
    inc = next(v*base for v in (1,1.5,2,2.5,3,4,5,6,8,10) if v*base >= space/3.4)
    p = max(0, -floor(log10(inc)) + int(inc % 1 != 0))
    if abs(inc-round(inc, max(0,p-1))) < 1e-8:
        p = max(0,p-1)
    lo, hi = low-.075*space, high+.075*space
    sy = lambda v: bottom-(v-lo)/(hi-lo)*(bottom-top)
    for i in range(ceil(lo/inc),floor(hi/inc)+1):
        v = inc*i
        y = sy(v)
        fig.line(left, y, right, y, LINE if i == 0 else GRID, 1.5 if i == 0 else 1)
        fig.text(left-11, y, f'{v:.{p}f}', 17, MUTED, 'num', 'r', 66)
    return sy


def grid(data, n):
    near = n == 16
    title = 'Q00 的近端点积   /   距离 0–16' if near else 'Q00 的平均点积随距离变化   /   距离 0–512'
    w, h = 2660, 1930
    fig = Figure(w,h)
    fig.header(title, '20 层    /    每头 128 维',
               '横轴为距离 d = m - n（token），0 表示当前位置。纵轴为该距离上实测 Q·K 的均值，含 96 维 NoPE，未除以 √128。各面板纵轴独立。')
    y = 101
    for i,(tone,name) in enumerate([(LOCAL,'局部层'),(GLOBAL,'全局层'),(REF,'旋转前'),(PEAK,'旋转后均值最高点')]):
        x = w-880+194*i
        if tone == REF:
            fig.dashed([(x,y),(x+53,y)])
        elif tone == PEAK:
            fig.mark(x+25,y,PEAK,8)
        else:
            fig.line(x,y,x+53,y,tone,4)
        fig.text(x+67,y,name,23,INK,'title')
    fig.line(45,187,w-45,187,LINE,1.5)
    for layer in LAYERS:
        row,col = divmod(layer-1,4)
        x, y = 35+col*652, 211+row*325
        left,top,right,bottom = x+82,y+53,x+618,y+266
        wide = layer in WIDE
        tone = GLOBAL if wide else LOCAL
        raw,pre,counts = (values[:n+1] for values in data[layer])
        peak = max(range(n+1),key=raw.__getitem__)
        if wide:
            fig.box(x+4,y-12,x+645,y+305,'#f6f7fd')
        fig.box(x+16,y+2,x+22,y+30,tone)
        fig.text(x+33,y+16,f'L{layer:02}',26,tone,'bold')
        fig.text(x+97,y+15,'全局' if wide else '局部',20,tone,'title')
        fig.text(x+619,y+16,f'd = {peak}     Q·K = {raw[peak]:.3f}',22,PEAK,'bold','r')
        sx = lambda d: left+(right-left)*d/n
        for d in range(0, n+1, n//8):
            xx = sx(d)
            fig.line(xx,top,xx,bottom,GRID)
            fig.text(xx,bottom+20,d,17,MUTED,'num','m')
        sy = yaxis(fig,raw+pre,left,top,right,bottom)
        fig.line(left,bottom,right,bottom,LINE)
        fig.dashed([(sx(d),sy(v)) for d,v in enumerate(pre)], REF, 2)
        fig.path([(sx(d),sy(v)) for d,v in enumerate(raw)],tone,2.8 if near else 2.15)
        if near:
            for d,v in enumerate(raw):
                fig.mark(sx(d),sy(v),tone,4.5)
        fig.mark(sx(peak),sy(raw[peak]),PEAK,7.2)
    fig.line(45,1847,w-45,1847,LINE,1.5)
    counts = {value for raw,pre,ns in data.values() for value in ns[:n+1]}
    desc = f'每个距离包含 {next(iter(counts)):,} 对位置。' if len(counts)==1 else ''
    fig.text(45,1887,desc+'只使用同一文档内已有至少 512 个历史 token 的查询。橙色数字为图示区间内旋转后平均点积的峰值及其距离，所有曲线均按整数距离连线。',22,TEXT,limit=w-90)
    fig.save('near.png' if near else 'q00.png')


def global_chart(data):
    counts = data[WIDE[0]][2]
    n = len(counts)-1
    sparse = next((d for d,v in enumerate(counts) if v<1000), n+1)
    assert all(a >= b for a,b in zip(counts,counts[1:]))
    w, h = 2530, 1980
    fig = Figure(w,h)
    fig.header('全局层 Q00 的完整距离曲线', '第 4、8、12、16、20 层',
               '横轴为距离 d = m - n（token）。蓝线为该距离上旋转后的 128 维 Q·K 均值，含 NoPE，未除以 √128。各层纵轴独立，橙点标记全程最高均值。')
    fig.line(45,187,w-45,187,LINE,1.5)
    left,right = 394, w-65
    sx = lambda d: left+(right-left)*d/n
    step = next(j for j in [50,100,200,250,500,1000,1500,2000,2500,4000] if j >= n/14)
    ticks = list(range(0,n-round(.7*step),step))+[n]
    def backdrop(top,bottom):
        if sparse <= n:
            fig.box(max(left,min(sx(sparse),right-3)),top,right,bottom,'#fff0da')
        for d in ticks:
            xx = sx(d)
            fig.line(xx,top,xx,bottom,GRID)
            fig.text(xx,bottom+21,f'{d:,}',18,MUTED,'num','m')
        fig.line(left,bottom,right,bottom,LINE)
    for j, layer in enumerate(WIDE):
        raw, pre, ns = data[layer]
        top = 215+j*274
        bottom = top+212
        backdrop(top,bottom)
        peak = max(range(n+1),key=raw.__getitem__)
        sy = yaxis(fig,raw,left,top,right,bottom)
        fig.path([(sx(d),sy(v)) for d,v in enumerate(raw)], GLOBAL, 1.5)
        fig.mark(sx(peak),sy(raw[peak]),PEAK,7.5)
        fig.text(43,top+28,f'L{layer:02}  Q00',31,GLOBAL,'bold')
        for k,(tag,val) in enumerate([('峰值距离',f'{peak:,}'),('平均点积',f'{raw[peak]:.3f}'),('峰处样本',f'{ns[peak]:,}')]):
            fig.text(45,top+86+45*k,tag,21,TEXT)
            fig.text(289,top+86+45*k,val,23,PEAK if k<2 else INK,'bold','r')
    fig.line(45,1573,w-45,1573,LINE,1.5)
    top,bottom = 1600,1816
    fig.text(44,top+26,'各距离的样本量',27,LOCAL,'title')
    fig.text(45,top+75,'五层共用  /  对数轴',21,TEXT)
    fig.text(45,top+131,f'近端   {counts[0]:,} 对',22,INK,'title')
    fig.text(45,top+173,f'最远   {counts[-1]:,} 对',22,INK,'title')
    backdrop(top,bottom)
    lmin = floor(log10(min(counts)))
    lmax = max(lmin+1,ceil(log10(max(counts))))
    sy = lambda v: bottom-(log10(v)-lmin)/(lmax-lmin)*(bottom-top)
    for i in range(lmin, lmax+1):
        y=sy(10**i)
        fig.line(left,y,right,y,GRID)
        fig.text(left-10,y,f'{10**i:,}',16,MUTED,'num','r',84)
    fig.path([(sx(d),sy(v)) for d,v in enumerate(counts)],LOCAL,2.7)
    fig.line(45,1878,w-45,1878,LINE,1.5)
    msg = f'从 d = {sparse:,} 起，每个距离不足 1,000 对样本，尾部的均值受个别样本影响较大。' if sparse <= n else '观察远端变化时请结合样本量。'
    fig.text(45,1923,'只计同一文档中已有至少 512 个历史 token 的查询。距离越远，满足条件的位置对越少。'+msg,22,TEXT,limit=w-90)
    fig.save('global.png')


if __name__ == '__main__':
    amplitudes()
    if (ROOT/'qk.csv').exists():
        dataset = read_distance()
        grid(dataset,512)
        grid(dataset,16)
        global_chart(dataset)
    else:
        print('qk.csv is missing, only amplitudes.png was generated.')
