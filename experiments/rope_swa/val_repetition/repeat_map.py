"""Plot unions of periodic windows in the 64 MegaMath validation rows, using Pillow."""
import json
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
SOURCE = 'megamath-web-pro'
N = 16384
SCALE = 2
W, H = 2160, 1920
INK, SUB, MUTED = '#142f43', '#3a5266', '#63788a'
TEAL, DARK = '#087d72', '#00645d'
APR, BROWN = '#f8b76a', '#9f4c0a'
BLANK, GRID = '#e9eff3', '#d2dfe7'


def merge(runs):
    """Half-open union. Count each token once even if multiple lags match."""
    merged = []
    for a, b in sorted((v['start'], v['stop']) for v in runs):
        if not merged or a > merged[-1][1]:
            merged.append([a,b])
        else:
            merged[-1][1] = max(merged[-1][1], b)
    return merged


def read_data():
    all_rows = {}
    mapped = {}
    for path in sorted((ROOT/'out').glob('*.json')):
        row, runs = json.loads(path.read_text())
        key = row['source'], row['row']
        assert key not in all_rows
        all_rows[key] = row
        if row['source'] != SOURCE:
            continue
        series = {}
        for v in runs:
            assert (v['source'],v['row']) == key
            assert 0 <= v['doc_start'] <= v['start'] < v['stop'] <= v['doc_stop'] <= N
            assert v['length'] == v['stop']-v['start'] >= max(1024, 3*v['lag'])
        for cut in (90,100):
            hits = [v for v in runs if v['min_width'] == 1024 and v['cut'] == cut]
            intervals = merge(hits)
            size = sum(b-a for a,b in intervals)
            assert size == row[f'span_1024_{cut}']
            series[cut] = (intervals, size)
            if cut == 100:
                # Use original strict runs, before unions across periods.
                series['lag'] = min(hits, key=lambda v:(-v['length'],v['lag']))['lag'] if hits else None
        assert all(any(a <= l and r <= b for a,b in series[90][0]) for l,r in series[100][0])
        mapped[row['row']] = series
    assert set(mapped) == set(range(64)) and len(all_rows) == 256
    counts = {c: sum(bool(v[c][1]) for v in mapped.values()) for c in (90,100)}
    lengths = {c: sum(v[c][1] for v in mapped.values()) for c in (90,100)}
    total = sum(v['span_1024_90'] for v in all_rows.values())
    assert total == lengths[90], 'Update caption if another validation source has matches.'
    return mapped, counts, lengths, total, len(all_rows)


@lru_cache(60)
def font(face, size):
    name = 'Hiragino Sans GB' if face in ('cn','title') else 'Menlo'
    index = {'cn':0,'title':2,'num':0,'bold':1}[face]
    return ImageFont.truetype('/System/Library/Fonts/'+name+'.ttc', SCALE*size, index=index)


def draw_map():
    data, counts, lengths, total, nrows = read_data()
    nmath = len(data)*N
    img = Image.new('RGB', (W*SCALE,H*SCALE), 'white')
    draw = ImageDraw.Draw(img)

    def text(x, y, msg, size=22, color=INK, face='cn', align='l'):
        f = font(face, size)
        msg = str(msg)
        dx = f.getlength(msg)*{'l':0,'r':1,'c':.5}[align]
        _, y0, _, y1 = f.getbbox('0' if face in ('bold','num') else '国')
        draw.text((round(x*SCALE-dx),round(y*SCALE-(y0+y1)/2)),msg,color,font=f)

    def rect(x,y,x2,y2,color):
        # Exclusive right edge: a nonempty one-token extension may be subpixel.
        l, t, r, b = [round(v*SCALE) for v in (x,y,x2,y2)]
        if r>l and b>t:
            draw.rectangle((l,t,r-1,b-1),fill=color)

    rect(0,0,W,7,DARK)
    text(54,48,'验证集检查    /    MegaMath-Web-Pro',26,DARK,'title')
    text(W-54,48,'64 行    ×    16,384 token',24,SUB,'title','r')
    text(52,113,'哪些位置出现了长段周期性重复？',51,INK,'title')
    text(53,174,'在三个验证数据源中，所有命中的区间都来自 MegaMath。覆盖率按 token 数计算，包含周期首次出现的部分。',25,SUB)
    rect(53,208,W-53,210,GRID)
    summary = [
        (54, f'{counts[90]} / {len(data)}', 'MegaMath 命中行数', f'其中 {counts[100]} 行含完全重复区间', INK),
        (560, f'{lengths[90]/nmath:.2%}', 'MegaMath 总覆盖率', f'至少 90% 匹配  ·  {lengths[90]:,} token', INK),
        (1098, f'{lengths[100]/nmath:.2%}', 'MegaMath 完全重复覆盖率',f'100% 匹配  ·  {lengths[100]:,} token', DARK),
        (1660, f'{total/(nrows*N):.2%}', '整个验证集总覆盖率',f'全部 {nrows} 行  ·  {nrows*N:,} token', INK),
    ]
    for x, value, label, note, tone in summary:
        if x>54:
            rect(x-35,238,x-34,368,GRID)
        text(x,248,label,24,SUB,'title')
        text(x-2,307,value,52,tone,'bold')
        text(x,361,note,21,MUTED)
    rect(53,399,W-53,401,GRID)
    text(54,446,'每行的位置分布',30,INK,'title')
    text(310,446,'横轴为行内 token 位置',22,SUB)
    for x, color, label in [(914, TEAL,'完全重复'),(1170, APR,'仅近似重复'),(1440, BLANK,'未命中')]:
        rect(x,434,x+50,458,color)
        text(x+64,446,label,22,INK,'title')
    text(W-54,446,'总覆盖 = 深色 + 浅橙色',22,SUB,'cn','r')
    for col in range(2):
        x0 = 52+1050*col
        left, right = x0+82,x0+682
        total_x, exact_x, lag_x = x0+793,x0+906,x0+1000
        xcoord = lambda i: left + (right-left)*i/N
        text(x0+22,511,'行号',20,SUB,'title','c')
        for i in range(0,N+1,N//4):
            text(xcoord(i),511,f'{i:,}',18,MUTED,'num','c')
        for x,label in [(total_x,'总覆盖'),(exact_x,'完全重复'),(lag_x,'周期')]:
            text(x,511,label,20,DARK if x==exact_x else SUB,'title','r')
        rect(x0,535,x0+1003,537,GRID)
        for j in range(32):
            row = 32*col+j
            y = 561+j*35 + (j//8)*9
            meta = data[row]
            spans, full = meta[90]
            strict, exact = meta[100]
            if j and not j%8:
                rect(x0,y-23,x0+1003,y-22,GRID)
            tone = INK if exact else (BROWN if full else MUTED)
            text(x0+21,y,f'{row:02d}',21,tone,'bold' if full else 'num','c')
            rect(left,y-11,right,y+11,BLANK)
            for i in range(N//4,N,N//4):
                rect(xcoord(i)-.5,y-11,xcoord(i)+.5,y+11,'#d5e0e8')
            for cells, color in ((spans,APR),(strict,TEAL)):
                for a,b in cells:
                    rect(xcoord(a),y-11,xcoord(b),y+11,color)
            if full:
                text(total_x,y,f'{full/N:.1%}',20,tone,'bold','r')
                text(exact_x,y,f'{exact/N:.1%}',20,DARK if exact else BROWN,'bold','r')
            else:
                for x in (total_x, exact_x):
                    text(x,y,'0%',18,'#8596a2','num','r')
            text(lag_x,y,meta['lag'] if exact else '-',20,SUB if exact else '#8596a2','num','r')
    rect(W/2-1,494,W/2+1,1695,GRID)
    rect(53,1705,W-53,1707,GRID)
    text(54,1751,'判定方法',23,DARK,'title')
    text(198,1751,'在同一文档内，取长度为 max(1024, 3 × 周期) 的窗口。相隔一个周期的 token ID 至少 90% 相同即命中，全部相同为完全重复。',22,SUB)
    text(54,1805,'统计口径',23,DARK,'title')
    text(198,1805,'各阈值分别合并重叠区间，每个位置只计一次。周期列显示最长完全重复区间的周期（单位为 token），若有并列则取最小周期。',22,SUB)
    approx_only = [r for r,v in data.items() if v[90][1] and not v[100][1]]
    if len(approx_only) == 1:
        r = approx_only[0]
        text(54,1859, f'第 {r} 行',23,BROWN,'title')
        text(198,1859,f'唯一只命中近似重复的行，共覆盖 {data[r][90][1]:,} 个 token。浅橙色区间不包含完全重复窗口已经覆盖的位置。',22,SUB)
    img.save(ROOT/'repeat_map.png',dpi=(192,192),compress_level=6)
    print(f'MegaMath: {counts} rows, {lengths} tokens; validation: {total:,} / {nrows*N:,} ({total/(nrows*N):.2%}).')


if __name__ == '__main__':
    draw_map()
