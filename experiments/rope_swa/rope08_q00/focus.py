"""Panel plot of the first-layer head and its KV0 control."""
from charts import Figure,LOCAL,GLOBAL,PEAK,INK,LINE,GRID,MUTED,WHITE,REF,TEXT
from summarize import P,read
import csv,numpy as np
TURQ=LOCAL;BLUE=GLOBAL;RED='#c64b12';PURPLE='#8b447e';SLATE='#475e75'
by={lab:[] for lab in ['L01Q00','L01Q01']}
with open(P/'qk.csv') as inp:
    for r in csv.DictReader(inp):
        if r['label'] not in by:break
        by[r['label']].append(r)
def series(key,head=1):
    return np.array([float(v[key]) for v in by[f'L01Q0{head}']])
def component(key):return series('rot_'+str(key))
fig=Figure(1770,1270)
fig.header('第一层 Q01 的自身峰从哪里来？','第一层     /     Q01 与共享 KV0 的 Q00',
    '横轴为相对距离 d = m - n。纵轴为实测平均内积或分量，保留原始尺度。每个距离用相同的 262,289 个查询。')
raw=series('raw');prior=series('pre_raw');no=series('nope');rope=series('rope')
def panel(x,y,title,yts,items,limit=512,marks=(),band=None):
    left=x+64;right=x+790;top=y+85;bot=y+362
    X=lambda d:left+(right-left)*d/limit
    Y=lambda v:bot-(v-yts[0])*(bot-top)/(yts[-1]-yts[0])
    fig.text(x,y,title,27,INK,'title')
    xp=x+2
    for name,vals,color,style in items:
        fig.line(xp,y+43,xp+31,y+43,color,3.4);fig.text(xp+41,y+43,name,20,color,'title');xp+=74+len(name)*18
    if band:
        fig.box(X(band[0]),top,X(band[1]),bot,'#fff1df')
    for v in yts:
        fig.line(left,Y(v),right,Y(v),GRID if v else '#9cb3c2',1.2)
        fig.text(left-15,Y(v),v,18,TEXT,'num','r')
    xt=[0,8,16,24,32,40,48,56,64] if limit==64 else range(0,513,64)
    for d in xt:
        fig.line(X(d),top,X(d),bot,GRID,1)
        fig.text(X(d),bot+22,d,18,TEXT,'num','m')
    for name,vals,color,style in items[::-1]:
        assert max(vals[:limit+1])<=yts[-1] and min(vals[:limit+1])>=yts[0],(title,name,min(vals[:limit+1]),max(vals[:limit+1]))
        points=[(X(d),Y(vals[d]))for d in range(limit+1)]
        if style=='dash':fig.dashed(points,color,2.2)
        else:fig.path(points,color,2.5 if limit==64 else 1.9)
    for vals,d,dx,dy,text,color in marks:
        a,b=X(d),Y(vals[d]);fig.mark(a,b,color,6)
        fig.text(a+dx,b+dy,text,18,color,'bold','l' if dx>=0 else 'r')
panel(49,217,'A    同一组 K，两条不同的 Q·K 曲线',[-80,-40,0,40,80],[
    ('Q01',raw,TURQ,''),('Q00',series('raw',0),BLUE,''),('Q01 旋转前',prior,REF,'dash')],marks=[(raw,0,14,-3,'74.76',TURQ)])
panel(925,217,'B    放大前 64 位，分开看 RoPE 和 NoPE',[0,20,40,60,80],[
    ('Q01 合计',raw,TURQ,''),('RoPE 32 维',rope,PURPLE,''),('NoPE 96 维',no,RED,'')],
    64,[(raw,16,9,-24,'d=16',TURQ),(rope,34,13,-23,'d=34',PURPLE),(no,0,26,-49,'46.91',RED)])
fig.line(995,409,1011,377,RED,1.5)
panel(49,682,'C    i = 7 在 203 附近高，i = 6 在这里低',[-30,-15,0,15,30],[
    ('i = 7',component(7),BLUE,''),('i = 6',component(6),RED,''),('i = 9',component(9),SLATE,'')],
    marks=[(component(7),203,8,-19,'d=203',BLUE),(component(6),493,-9,-19,'d=493',RED)])
rs=[r for r in read('repeats.csv') if r['label']=='L01Q01']
# Plot only prior keys; d=0 is excluded from both curves.
arr=[np.r_[np.nan,[float(r[k]) for r in rs]] for k in ['qk_same','qk_diff']]
def history():
    y=682;x=925;left=x+64;right=x+790;top=y+85;bot=y+362
    X=lambda d:left+(right-left)*(d-1)/511
    low=min(0,np.nanmin(arr));high=np.nanmax(arr)
    floor=int(np.floor(low/20)*20);ceil=int(np.ceil(high/20)*20)
    Y=lambda v:bot-(v-floor)*(bot-top)/(ceil-floor)
    fig.text(x,y,'D    相同 token 的历史位置得分更高',27,INK,'title')
    for j,(name,col) in enumerate([('同 ID',TURQ),('不同 ID',SLATE)]):
        xp=x+2+160*j;fig.line(xp,y+43,xp+31,y+43,col,3.4);fig.text(xp+41,y+43,name,20,col,'title')
    fig.text(right,y+43,'只看历史位置，排除自身',19,TEXT,'cn','r')
    for v in range(floor,ceil+1,20):
        fig.line(left,Y(v),right,Y(v),GRID,1.2);fig.text(left-15,Y(v),v,18,TEXT,'num','r')
    for d in [1,*range(64,513,64)]:
        fig.line(X(d),top,X(d),bot,GRID,1)
        fig.text(X(d),bot+22,d,18,TEXT,'num','m')
    for vals,col in zip(arr,[TURQ,SLATE]):
        fig.path([(X(d),Y(vals[d])) for d in range(1,513)],col,1.9)
history()
fig.line(45,1103,1720,1103,LINE,1.5)
fig.box(45,1126,1720,1240,'#edf6f5')
for j,(text,info) in enumerate([('74.76  →  27.85','去掉 NoPE 后，自身内积'),('15.71%  →  2.68%','去掉 NoPE 后，历史同 ID 注意力'),('6.90%  →  24.80%','去掉 i=7 后，最远 65 位注意力')]):
    xp=320+555*j
    fig.text(xp,1162,text,29,INK,'title','m');fig.text(xp,1206,info,21,TEXT,'cn','m')
fig.save('q01.png')
