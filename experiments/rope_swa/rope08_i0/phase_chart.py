"""Render the Q21 phase intervention in phase_test.csv as a compact figure."""
import csv
from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
MODES = ('earlier_peak','actual','later_peak')
SCALE = 3


@lru_cache(maxsize=30)
def font(kind,size):
    names = {'cn':('Hiragino Sans GB',0),'title':('Hiragino Sans GB',2),
             'num':('Menlo',0),'bold':('Menlo',1)}
    name,index = names[kind]
    return ImageFont.truetype('/System/Library/Fonts/'+name+'.ttc', SCALE*size, index=index)


def render():
    with (HERE/'phase_test.csv').open(encoding='utf-8-sig',newline='') as f:
        records = [r for r in csv.DictReader(f) if r['mode'] in MODES
                   and r['label'] in [f'L02Q{h}' for h in range(20,24)]]
    data = {(r['label'],r['mode']):r for r in records}
    assert len(records)==len(data)==12 and {int(r['n']) for r in records}=={12873}
    for (_,mode),row in data.items():
        j=MODES.index(mode)
        weights = [float(row[f'p{d}']) for d in range(3)]
        assert 0 < sum(weights) <= 1 and weights.index(max(weights))==j
        # In all 12 segments, the peak of the mean over the full 513 positions
        # is at the indicated distance. This does not mean every query follows.
        assert int(row[f'rows_peak{j}'])==12
    width,height=780,546
    im=Image.new('RGB',(width*SCALE,height*SCALE),'white')
    g=ImageDraw.Draw(im)
    ink,sub,teal='#142f44','#415d70','#006b60'

    def box(x,y,w,h,c):
        g.rectangle((SCALE*x,SCALE*y,SCALE*(x+w)-1,SCALE*(y+h)-1),fill=c)

    def text(x,y,s,k='cn',size=17,c=ink,a='l',limit=None):
        f=font(k,size)
        w=f.getlength(s)
        left=round(SCALE*x-{'l':0,'r':w,'c':w/2}[a])
        assert left>=0 and left+w<=SCALE*width and (not limit or w<=limit*SCALE),s
        _,t,_,b=f.getbbox('0' if k in ('num','bold') else '国')
        g.text((left,round(SCALE*y-(t+b)/2)),s,font=f,fill=c)

    box(22,10,736,4,teal)
    text(22,41,'只转动 i = 0 的 K 向量，注意力峰就跟着移动','title',25,ink,limit=596)
    text(758,41,'0.8B  /  第 2 层','title',17,teal,'r')
    text(22,82,'Q21 的平均注意力权重','title',20,teal)
    text(758,82,f"{int(records[0]['n']):,} 个查询   ·   深色为该行峰值",'cn',16,sub,'r')
    for j,(label,w,x) in enumerate([('K 的旋转角',160,22),('自己',192,182),('前一位',192,374),('前两位',192,566)]):
        box(x,110,w-2,50,ink)
        text(x+w/2,135,label+('' if not j else f'   d = {j-1}'),'title',17,'white','c')
    for j,(mode,angle) in enumerate(zip(MODES,('-1 弧度','原始相位','+1 弧度'))):
        y=163+75*j
        box(22,y,158,72,'#e8eff4')
        text(101,y+36,angle,'title',20,ink,'c')
        for d in range(3):
            val=float(data['L02Q21',mode][f'p{d}'])
            x=182+d*192
            is_peak=d==j
            box(x,y,190,72,teal if is_peak else '#f2f6f8')
            text(x+95,y+36,f'{val:.2%}','bold' if is_peak else 'num',
                 29 if is_peak else 23,'white' if is_peak else sub,'c')
    box(22,404,736,54,'#e1f3ed')
    text(390,431,'Q20–Q23 在全部 12 段中，平均注意力峰均按 0 → 1 → 2 移动。','title',18,teal,'c',721)
    text(22,484,'只旋转第 2 层 KV3 在坐标 (0, 16) 上的 K，其他分量不变，再计算 softmax。','cn',16,sub,limit=735)
    text(22,520,'每行仅列最近三个位置，未计入更远位置的权重，合计小于 100%。','cn',16,sub,limit=735)
    im.save(HERE/'phase.png',dpi=(216,216))


if __name__=='__main__':
    render()
