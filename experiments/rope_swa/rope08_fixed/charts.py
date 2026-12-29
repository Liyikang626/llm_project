"""Draw 60 fixed-coefficient RoPE figures. Run with Python 3, NumPy and Pillow on macOS."""
import argparse
from functools import lru_cache
from pathlib import Path
from math import ceil, floor, log10

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
MODES = {
    'P001': (0, 'P001    /    Q = engineers     K = software    /    原始距离 1'),
    'mean108': (108, '108 个固定 token 对    /    各对的点积曲线等权平均'),
    'visible': (109, '32 行验证数据    /    所有可见位置对的平均系数'),
}
INK, TEXT, MUTED = '#102d43', '#395166', '#52697c'
LOCAL, GLOBAL, PEAK = '#007965', '#4057b1', '#bf4610'
LINE, GRID, NEAR = '#cad9e3', '#e0e9ef', '#f2f6f9'
BAND, WHITE = '#bac6eb', '#ffffff'
S = 2
W, H = 3100, 2100


@lru_cache(100)
def font(face, size):
    name = 'Menlo' if face in ('num','bold') else 'Hiragino Sans GB'
    idx = {'cn':0,'title':2,'num':0,'bold':1}[face]
    return ImageFont.truetype('/System/Library/Fonts/'+name+'.ttc', S*size, index=idx)


class Sheet:
    def __init__(self):
        self.im = Image.new('RGB',(W*S,H*S),WHITE)
        self.g = ImageDraw.Draw(self.im)

    def text(self,x,y,s,sz=20,c=INK,face='cn',anchor='l'):
        s = str(s)
        f = font(face,sz)
        dx = {'l':0, 'c':.5, 'r':1}[anchor]*f.getlength(s)
        _,y1,_,y2 = f.getbbox('0' if face in ('num','bold') else '国')
        self.g.text((round(x*S-dx),round(y*S-(y1+y2)/2)),s,c,font=f)

    def box(self,x,y,x2,y2,c):
        self.g.rectangle((round(x*S),round(y*S),round(x2*S),round(y2*S)),c)

    def line(self,x,y,x2,y2,c=GRID,width=1):
        self.g.line((round(S*x),round(S*y),round(S*x2),round(S*y2)),c,round(S*width))

    def mark(self,x,y,c,r=6):
        self.g.ellipse(((x-r)*S,(y-r)*S,(x+r)*S,(y+r)*S),fill=c,outline=WHITE,width=S)

    def poly(self,xx,yy,c,width=2):
        self.g.line(list(zip(np.round(xx*S).tolist(),np.round(yy*S).tolist())),
                    fill=c,width=round(width*S),joint='curve')

    def save(self,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        self.im.save(path,dpi=(192,192),compress_level=4)
        self.im.close()


def subplot(fig,values,left,top,right,bottom,tone,peak,near=False):
    """Values at integer d. On global panels, show extrema and mean in bins of 32."""
    n = len(values)-1
    longrange = n>512
    lo, hi = float(values.min()), float(values.max())
    rng = max(hi-lo,1.e-5)
    base = 10**floor(log10(rng/3))
    step = next(v*base for v in (1,1.5,2,2.5,3,4,5,6,8,10) if v*base>=rng/3.4)
    precision = next(p for p in range(10) if abs(step-round(step,p))<1e-8)
    lo, hi = lo-.08*rng, hi+.08*rng
    sx = lambda d: left+(right-left)*d/n
    sy = lambda z: bottom-(bottom-top)*(z-lo)/(hi-lo)
    xticks = [0,4,8,12,16] if near else ([0,4096,8192,12288,16383] if longrange else [0,128,256,384,512])
    for d in xticks:
        x = sx(d)
        fig.line(x,top,x,bottom,LINE if near else GRID)
        fig.text(x,bottom+20,str(d),17,MUTED,'num','c')
    for i in range(ceil(lo/step),floor(hi/step)+1):
        v = i*step
        y = sy(v)
        fig.line(left,y,right,y,'#b1c4cf' if i==0 else (LINE if near else GRID),1.3 if i==0 else 1)
        fig.text(left-9,y,f'{v:.{precision}f}',16,MUTED,'num','r')
    fig.line(left,bottom,right,bottom,LINE)
    if longrange:
        groups = values.reshape(512,32)
        xx = sx(np.arange(512)*32+15.5)
        lower,upper = sy(groups.min(axis=1)),sy(groups.max(axis=1))
        # Preserve all per-bin extrema. The peak mark below always uses its own exact d.
        for x,a,b in zip(xx,lower,upper):
            fig.line(x,a,x,b,BAND,1)
        fig.poly(xx,sy(groups.mean(axis=1)),tone,1.45)
    else:
        fig.poly(sx(np.arange(n+1)),sy(values),tone,2.4 if near else 2.0)
    if near:
        for i,v in enumerate(values):
            fig.mark(sx(i),sy(v),INK if i==1 else tone,5.2 if i==1 else 3.5)
    if peak<=n:
        fig.mark(sx(peak),sy(values[peak]),PEAK,7)


def render(mode,layer,f):
    fig = Sheet()
    label = MODES[mode][1]
    wide = (layer%4 == 0)
    tone = GLOBAL if wide else LOCAL
    kind = '全局注意力' if wide else '局部注意力'
    n = f.shape[-1]-1
    peaks = np.argmax(f,axis=1)
    count = np.count_nonzero(peaks==1)
    fig.box(0,0,W,7,tone)
    fig.text(52,46,'0.8B    /    Partial RoPE    /    '+label,26,tone,'title')
    fig.text(50,108,f'第 {layer:02} 层   /   {kind}   /   固定 Q、K 的旋转点积',46,INK,'title')
    fig.text(52,170,'横轴为相对距离 d = m - n（token）。纵轴 F(d) 仅含 32 维 RoPE，未除以 √128。只改变旋转角，保持输入向量不变。',24,TEXT)
    fig.text(W-53,49,f'全程峰值位于 d = 1 的头     {count} / 24',29,PEAK,'title','r')
    x = W-1395
    fig.line(x,110,x+48,110,tone,4)
    fig.text(x+62,110,f'左图   0 至 {n:,}',24,TEXT,'title')
    fig.box(x+371,91,x+426,129,NEAR)
    fig.text(x+441,110,'右图   0 至 16',24,TEXT,'title')
    fig.mark(x+758,110,PEAK,8)
    fig.text(x+786,110,'全程最高点',24,TEXT,'title')
    fig.mark(x+1080,110,INK,7)
    fig.text(x+1107,110,'d = 1',24,TEXT,'title')
    fig.text(W-53,169,'各子图纵轴独立。峰值取完整整数范围内的最大值，重合时优先标示峰值。',22,MUTED,'cn','r')
    fig.line(48,209,W-48,209,LINE,1.5)
    for h, vals in enumerate(f):
        r,c = divmod(h,4)
        x,y = 39+c*758,230+r*292
        peak = int(peaks[h])
        if c>0:
            fig.line(x-4,y,x-4,y+266,GRID)
        if r>0:
            fig.line(x+8,y-14,x+742,y-14,LINE)
        fig.box(x+15,y+2,x+20,y+30,tone)
        fig.text(x+33,y+16,f'Q{h:02d}',28,tone,'bold')
        fig.text(x+103,y+16,f'KV{h//6}',19,MUTED,'bold')
        fig.text(x+170,y+16,'峰',20,PEAK,'title')
        fig.text(x+197,y+16,f'd={peak}',22,PEAK,'bold')
        fig.text(x+481,y+16,f'F={vals[peak]:.3f}',21,PEAK,'bold','r')
        fig.text(x+730,y+16,f'F(1)={vals[1]:.3f}',21,INK,'bold','r')
        fig.box(x+505,y+44,x+744,y+265,NEAR)
        subplot(fig,vals,x+78,y+56,x+472,y+228,tone,peak)
        subplot(fig,vals[:17],x+571,y+56,x+719,y+228,tone,peak,True)
    fig.line(48,1990,W-48,1990,LINE,1.5)
    if wide:
        note = '左图每 32 个连续整数距离为一组，浅蓝带表示组内最小值至最大值，蓝线表示组内均值。右图逐点显示。峰值由 16,384 个原始值直接确定。'
    else:
        note = '左右图均按整数距离逐点连线。左图包含窗口内的 513 个位置，右图放大最近 17 个位置。d = 0 表示当前位置，d = 1 表示前一个位置。'
    fig.text(50,2042,note,23,TEXT)
    fig.text(W-50,2042,'F(d) = Σ [ Aᵢ cos(θᵢd) + Bᵢ sin(θᵢd) ]',24,INK,'num','r')
    fig.save(ROOT/'figures'/mode/f'layer_{layer:02d}.png')
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modes',nargs='+',choices=list(MODES),default=list(MODES))
    parser.add_argument('--layers',nargs='+',type=int,choices=list(range(1,21)),default=list(range(1,21)))
    args = parser.parse_args()
    with np.load(ROOT/'data'/'coeff.npz') as z:
        A,B,theta,labels,reference = (z[k] for k in ('A','B','theta','labels','reference'))
    assert A.shape == B.shape == (110,20,24,16)
    assert theta.shape == (16,)
    phase = theta[:,None]*np.arange(16384)
    cos, sin = np.cos(phase), np.sin(phase)
    for mode in args.modes:
        idx = MODES[mode][0]
        assert labels[idx]==mode
        counts = []
        for layer in args.layers:
            n = 16384 if layer%4==0 else 513
            a,b = A[idx,layer-1], B[idx,layer-1]
            f = np.einsum('hi,id->hd',a,cos[:,:n]) + np.einsum('hi,id->hd',b,sin[:,:n])
            assert np.isfinite(f).all()
            np.testing.assert_allclose(f[:,0], a.sum(axis=1),atol=1.e-9)
            if mode=='P001':
                np.testing.assert_allclose(f[:,1],reference[0,layer-1],atol=1.e-9)
            counts.append(render(mode,layer,f))
            print(f'{mode} L{layer:02d}: {counts[-1]}/24 at d=1',flush=True)
        print(f'{mode} total {sum(counts)} / {len(counts)*24}',flush=True)


if __name__=='__main__':
    main()
