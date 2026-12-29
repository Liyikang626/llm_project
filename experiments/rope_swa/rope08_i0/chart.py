"""Reproduce i0.png from the archived 0.8B measurements on macOS."""
import csv
from functools import lru_cache
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

P = Path(__file__).resolve().parent
W,H = 2150,2170
R = W-42
INK,SUB,TEAL,BLUE,ORANGE = '#152d42','#435d70','#007366','#315d9c','#b14d16'
GRID,FOG,MINT,SKY,APRICOT = '#d6e1e8','#eff4f7','#dff2ed','#e3ebf9','#ffead9'
FONTS = {'cn':('Hiragino Sans GB',0), 'title':('Hiragino Sans GB',2),
         'num':('Menlo',0), 'bold':('Menlo',1)}
HEAD = 'L02Q21'


def rows(name):
    with (P/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def read():
    dirs = {(int(r['head']),int(r['i'])):r for r in rows('directions.csv')
            if r['layer']=='2' and r['kv']=='3'}
    att = {int(r['head']):r for r in rows('data/attention.csv')
           if r['source']=='all' and r['layer']=='2' and r['kv_head']=='3'}
    cf = {r['mode']:r for r in rows('data/counterfactuals.csv') if r['label']==HEAD}
    margins = {int(r['compare_d']):r for r in rows('margins.csv') if r['label']==HEAD}
    paths = {r['mode']:r for r in rows('path_results.csv') if r['label']=='L06Q00'}
    freq = {int(r['i']):r for r in rows('data/rope.csv') if r['layer']=='2' and r['head']=='21'}
    assert sorted(att)==list(range(18,24)) and len(dirs)==96 and len(freq)==16
    assert len({dirs[h,0]['k_angle'] for h in att})==1
    assert len({a['n_full_history'] for a in att.values()})==1
    assert len({m['query_count'] for m in margins.values()})==1
    assert len({p['n'] for p in paths.values()})==1
    for h in att:
        assert max(range(16),key=lambda i:float(dirs[h,i]['C']))==int(att[h]['peak_i'])
        assert int(att[h]['peak_distance_bin'])==1
    assert int(att[21]['peak_i'])==0 and float(freq[0]['theta'])==1
    for key in ('prev','self','mass_65_plus','prev_is_top'):
        assert math.isclose(float(att[21][key]),float(cf['actual'][key]))
    # Only the diagram at the left of section 3 uses distance-independent A,B.
    wave = [[(float(freq[i]['A'])*math.cos(d*float(freq[i]['theta']))+
              float(freq[i]['B'])*math.sin(d*float(freq[i]['theta'])))/math.sqrt(128)
             for i in range(16)] for d in range(513)]
    full=[math.fsum(v) for v in wave]
    no7=[s-v[7] for s,v in zip(full,wave)]
    for d,m in margins.items():
        assert math.isclose(full[1]-full[d],float(m['fixed_total']),abs_tol=1e-9)
        assert math.isclose(sum(float(m[k]) for k in ('i0','i1','i7','rest','nope')),
                            float(m['actual']),abs_tol=1e-8)
    assert full.index(max(full))==1 and no7.index(max(no7))==428
    for mode in ('d1','d2'):
        x=float(paths[mode]['after'])-float(paths['baseline']['after'])
        assert math.isclose(x,float(paths[mode]['after_delta']),abs_tol=1e-10)
    return dirs,att,cf,margins,paths,full,no7


@lru_cache(maxsize=64)
def font(kind,size):
    file,idx=FONTS[kind]
    return ImageFont.truetype('/System/Library/Fonts/'+file+'.ttc',2*size,index=idx)


def render():
    dirs,att,cf,margins,paths,full,no7=read()
    im=Image.new('RGB',(2*W,2*H),'white')
    g=ImageDraw.Draw(im)
    def box(x,y,w,h,c):
        if w>0 and h>0:
            g.rectangle((round(2*x),round(2*y),round(2*(x+w))-1,round(2*(y+h))-1),fill=c)
    def line(pts,c=GRID,w=1.5):
        g.line([(round(2*x),round(2*y)) for x,y in pts],fill=c,width=round(2*w),joint='curve')
    def point(x,y,r,c,fill=None):
        g.ellipse((2*(x-r),2*(y-r),2*(x+r),2*(y+r)),fill=fill or c,outline=c,width=4)
    def text(x,y,s,k='cn',size=22,col=INK,align='l',limit=None):
        s=str(s)
        f=font(k,size)
        while limit and f.getlength(s)>2*limit and size>15:
            size-=1
            f=font(k,size)
        width=f.getlength(s)
        start=round(2*x-{'l':0,'c':width/2,'r':width}[align])
        if start<0 or start+width>2*W or (limit and width>2*limit):
            raise ValueError(f'Text overflow: {s}')
        _,a,_,b=f.getbbox('0' if k in ('num','bold') else '国')
        g.text((start,round(2*y-(a+b)/2)),s,font=f,fill=col)
    def section(y,num,title,note):
        box(42,y-52,W-84,2,GRID)
        box(42,y-20,52,41,TEAL)
        text(68,y,num,'bold',23,'white','c')
        text(112,y,title,'title',30)
        text(R,y,note,'cn',21,SUB,'r')
    def header(x,y,widths,names):
        for w,s in zip(widths,names):
            box(x,y,w-1,49,INK)
            text(x+w/2,y+24,s,'title',20,'white','c',w-10)
            x+=w
    def pct(v):
        return f'{float(v):.2%}'

    box(42,15,W-84,6,TEAL)
    text(42,70,'第 2 层 Q21 如何选中前一个 token？','title',45)
    text(R,70,'0.8B  Partial RoPE    /    局部注意力    /    窗口距离 0–512','cn',25,SUB,'r')
    q=att[21]
    text(42,132,f"Q21 给前一个位置的平均注意力为 {pct(q['prev'])}，它在 {pct(q['prev_is_top'])} 的查询中得分最高。","title",27,TEAL)
    text(R,132,'d 为向前的距离。d = 0 是当前位置，d = 1 是前一个位置。','cn',22,SUB,'r')

    section(220,'01','六个查询头共享 KV3，四个头的最大振幅在 i = 0','C 为未缩放振幅，角度单位为弧度。最后两列分别统计平均权重与得分第一的比例。')
    widths=[118,112,197,197,154,145,194,207]
    header(42,266,widths,['查询头','主频 i','C (i = 0)','C (i = 7)','φ (i = 0)','ρ (i = 0)','d = 1 权重','d = 1 排第一'])
    for n,h in enumerate(range(18,24)):
        a=att[h]
        d0,d7=dirs[h,0],dirs[h,7]
        vals=[f'Q{h}',a['peak_i'],f"{float(d0['C']):.3f}",f"{float(d7['C']):.3f}",
              f"{float(d0['a']):.3f}",f"{float(d0['rho']):.4f}",pct(a['prev']),pct(a['prev_is_top'])]
        x,y=42,316+49*n
        for j,(v,w) in enumerate(zip(vals,widths)):
            bg=MINT if h==21 else FOG if n%2 else '#f8fafc'
            color=TEAL if h==21 else INK
            if j==1:
                bg,color=(TEAL if v=='0' else BLUE),'white'
            box(x,y,w-1,48,bg)
            if j in (2,3):
                box(x+3,y+6,round((w-9)*float(v)/80),36,'#afe0d5' if j==2 else '#c3d5f2')
            text(x+w/2,y+24,v,'bold' if j<2 or h==21 else 'num',23,color,'c',w-10)
            x+=w
    text(42,650,'i = 0 时，每个 token 旋转 1 弧度。相位 φ 的数值等于最小正峰位 a。ρ 越接近 1，位置对间的相位越一致。','cn',21,SUB)

    # Unit directions of the mean vectors; these do not replace the pooled phase.
    box(1402,266,2,397,GRID)
    text(1440,292,'Q21 在第 0 个平面上的平均方向','title',25)
    cx,cy=1636,556
    aq,ak=[float(dirs[21,0][key]) for key in ('q_angle','k_angle')]
    def ray(angle,r):
        return cx+math.cos(angle)*r,cy-math.sin(angle)*r
    line([(1446,cy),(1840,cy)],GRID,2)
    line([(cx,365),(cx,587)],GRID,2)
    line([ray(math.pi*i/120,169) for i in range(121)],GRID,2)
    line([ray(aq+(ak-aq)*i/70,90) for i in range(71)],ORANGE,4)
    for angle,col in ((aq,TEAL),(ak,BLUE)):
        end=ray(angle,169)
        line([(cx,cy),end],col,4)
        point(*end,6,col)
    text(1690,379,f"Q   {aq:.3f}",'bold',22,TEAL)
    text(1445,431,f"K   {ak:.3f}",'bold',22,BLUE)
    text(1855,468,'K 与 Q 的角差','cn',21,SUB)
    text(1855,519,f"{ak-aq:.3f} rad",'bold',27,ORANGE)
    text(1440,612,'方向由所有 token 的平均向量计算。','cn',21,SUB)
    text(1440,648,'表中 φ 由可见位置对的平均系数计算。','cn',21,SUB)

    section(750,'02','Q21 的实际注意力集中在 d = 1',f"每头 {int(q['n_full_history']):,} 个具有完整 512 步历史的查询，逐查询做 softmax 后取平均。")
    text(42,809,'原始注意力按距离分组','title',25)
    text(1010,809,'区间内的权重相加','cn',20,SUB,'r')
    mass=[float(q['self']),float(q['prev']),float(q['mass_0_2'])-float(q['self'])-float(q['prev']),
          float(q['mass_0_8'])-float(q['mass_0_2']),float(q['mass_9_16']),float(q['mass_17_64']),float(q['mass_65_plus'])]
    assert min(mass)>0 and math.isclose(sum(mass),1,abs_tol=1e-8)
    for v in (0,.2,.4,.6,.8):
        y=1102-272*v
        line([(118,y),(1010,y)])
        text(103,y,f'{v:.0%}','num',18,SUB,'r')
    for j,(name,v) in enumerate(zip(('0','1','2','3–8','9–16','17–64','65–512'),mass)):
        x,y=182+j*127,1102-272*v
        col=TEAL if j==1 else ORANGE if j==6 else BLUE
        box(x-34,y,68,1102-y,col)
        text(x,y-19,pct(v),'bold',19,col,'c')
        text(x,1132,name,'title',20,SUB,'c')
    text(563,1175,'向前距离 d（token）','cn',20,SUB,'c')
    box(1050,799,2,393,GRID)
    text(1090,809,'固定 Q、K 后修改打分，再算注意力','title',25)
    widths=[263,167,174,202,212]
    header(1090,852,widths,['Q21 的打分','d = 0','d = 1','d = 65–512','平均距离'])
    for j,(mode,title) in enumerate([('actual','原始打分'),('drop_peak','去掉 i = 0 整项'),('unrotate','仅停转 i = 0'),('drop7','去掉 i = 7 整项')]):
        r=cf[mode]
        vals=[title,pct(r['self']),pct(r['prev']),pct(r['mass_65_plus']),f"{float(r['mean_distance']):.2f}"]
        x,y=1090,903+j*51
        for k,(val,w) in enumerate(zip(vals,widths)):
            special=(j,k) in ((0,2),(1,1),(2,1),(3,3))
            col=ORANGE if special and j==3 else TEAL if special else INK
            bg=APRICOT if special and j==3 else MINT if special else FOG if j%2 else '#f8fafc'
            box(x,y,w-1,50,bg)
            text(x+w/2,y+25,val,'title' if k==0 else 'bold' if special else 'num',21,col,'c')
            x+=w
    text(1090,1147,'停转保留该平面的普通点积。去掉整项则将该平面的贡献设为零。','cn',21,SUB)
    text(1090,1180,'两种操作都固定其他分量，未重训模型。','cn',21,SUB)

    section(1270,'03','同样是余弦高点，d = 1 和 d = 428 如何区分？','左侧固定系数作图，右侧使用对应距离的真实 Q、K。两边打分均除以 √128。')
    text(42,1328,'固定系数的旋转项之和','title',25)
    text(1015,1328,'不含 NoPE，纵轴为分数','cn',20,SUB,'r')
    for j,(color,s) in enumerate(((TEAL,'全部 16 项'),(ORANGE,'去掉 i = 7'))):
        x=110+j*292
        line([(x,1380),(x+48,1380)],color,3)
        point(x+24,1380,4,color,'white')
        text(x+63,1380,s,'cn',20,color)
    text(1015,1380,'仅展示两段距离','cn',19,SUB,'r')
    for j,(start,anchor) in enumerate(((0,1),(420,428))):
        left=107+483*j
        X=lambda d:left+27.4*(d-start)
        Y=lambda v:1588-10*v
        box(X(anchor)-11,1416,22,245,'#f9eadb')
        for tick in (-5,0,5,10,15):
            line([(left,Y(tick)),(X(start+15),Y(tick))],GRID,2 if tick==0 else 1)
            text(left-12,Y(tick),tick,'num',17,SUB,'r')
        for d in range(start,start+16,3):
            text(X(d),1686,d,'num',17,SUB,'c')
        for data,color in ((full,TEAL),(no7,ORANGE)):
            pts=[(X(d),Y(data[d])) for d in range(start,start+16)]
            line(pts,color,3)
            for x,y in pts:
                point(x,y,3.4,color,'white')
            point(X(anchor),Y(data[anchor]),6,color)
        text(X(anchor)+10,1411,f'd = {anchor}','bold',19,ORANGE,'c')
    text(42,1737,'在 d = 0–512 的整数距离上，合成曲线最高点从 1 移到 428。','cn',21,SUB)
    text(42,1772,'这是固定平均系数的结果，不能据此推断实际注意力峰值移到 428。','cn',20,SUB)
    box(1050,1316,2,468,GRID)
    text(1090,1328,'实测分差    /    d = 1 的分数减去对照距离的分数','title',25)
    text(1090,1373,f"{int(margins[0]['query_count']):,} 个查询。胜率为 d = 1 得分更高的比例。",'cn',21,SUB)
    widths=[104,156,151,151,222,234]
    header(1090,1411,widths,['对照 d','总分差','i = 0 项','i = 7 项','去掉 i = 0 后胜率','去掉 i = 7 后胜率'])
    for j,d in enumerate((0,2,7,428,512)):
        m=margins[d]
        x,y=1090,1462+j*46
        values=[d,*[f"{float(m[k]):+.3f}" for k in ('actual','i0','i7')],
                pct(m['fraction_win_no0']),pct(m['fraction_win_no7'])]
        for k,(v,w) in enumerate(zip(values,widths)):
            hit=(j,k) in ((0,2),(0,4),(3,3),(3,5))
            color=(TEAL if j==0 else ORANGE) if hit else INK
            bg=(MINT if j==0 else APRICOT) if hit else FOG if j%2 else '#f8fafc'
            box(x,y,w-1,45,bg)
            text(x+w/2,y+22,v,'bold' if hit else 'num',21,color,'c')
            x+=w
    text(1090,1737,'总分差含 16 个旋转项和 NoPE。表内仅拆出 i = 0、7 两项。','cn',21,SUB)
    text(1090,1772,'原始打分下，d = 1 对 d = 0、428 的胜率分别为 '+pct(margins[0]['fraction_win'])+'、'+pct(margins[428]['fraction_win'])+'。','cn',20,SUB)

    section(1860,'04','屏蔽第 2 层 Q20–23 的某个距离后，重算第 6 层 Q00','12 行验证样本，12,873 个查询。四个头同时干预，无法单独归因于 Q21。')
    text(42,1919,'观察指标为第 6 层 Q00 分给以下位置的注意力总和，按查询取均值。','cn',22,SUB)
    text(42,1966,'这些位置紧跟在当前 token 此前出现的位置之后。','title',24)
    base=float(paths['baseline']['after'])
    text(42,2031,f"原始均值   {base:.2%}",'title',30,TEAL)
    text(42,2090,'区间为按数据源分层、按行配对重采样得到的 95% 区间。','cn',20,SUB)
    text(42,2129,'区间反映验证行抽样波动，未覆盖重复训练的不确定性。','cn',20,SUB)
    X=lambda v:1390+150*(v+3)
    text(1000,1920,'干预','title',21,SUB)
    text(1239,1920,'干预后均值','title',21,SUB,'c')
    text(1630,1920,'相对原始均值的变化（百分点）','title',21,SUB,'c')
    text(2107,1920,'变化量','title',21,SUB,'r')
    for tick in range(-3,2):
        line([(X(tick),1952),(X(tick),2087)],INK if tick==0 else GRID,1.5)
        text(X(tick),2116,tick,'num',19,SUB,'c')
    for y,mode,color in [(1985,'d1',ORANGE),(2055,'d2',BLUE)]:
        p=paths[mode]
        lo,mid,hi=[100*float(p[k]) for k in ('after_lo','after_delta','after_hi')]
        text(1000,y,'屏蔽 d = '+mode[1],'title',22,color)
        text(1239,y,pct(p['after']),'bold',23,color,'c')
        line([(X(lo),y),(X(hi),y)],color,4)
        for v in (lo,hi):
            line([(X(v),y-8),(X(v),y+8)],color,2.5)
        point(X(mid),y,7,color)
        text(2107,y,f'{mid:+.2f}','bold',22,color,'r')
    im.save(P/'i0.png',dpi=(192,192))


if __name__=='__main__':
    render()
