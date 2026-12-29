"""Detect within-row repetition. Use exactly the same eligible queries for every d up to 512."""
from summarize import *
from charts import Figure,LOCAL,GLOBAL,INK,GRID,PEAK,TEXT,LINE
order=read('data/validation_rows.csv')
reps=[];records=[];agg={};one={};rest={};trim={};second={}
for j,r in enumerate(order):
    with np.load(P/f'rows/{j:02d}.npz') as v:
        z=v['L04Q00']
        n=int(z[0,0]);xs=z[:,6]/z[:,0];d=xs[1:513].argmax()+1
        reps.append(dict(j=j,source=r['source'],row=r['row'],n=n,d=int(d),share=xs[d],same374=xs[374],p373_l6=v['L06Q00'][373,4]/n))
        for name in LABELS:
            a=v[name]
            for group in [agg,one if j==5 else rest]+([trim] if xs[d]<.25 else [])+([second] if j==9 else []):
                if name not in group:group[name]=np.zeros((16384 if int(name[1:3])%4==0 else 513,7))
                group[name][:len(a)]+=a[:,[0,1,2,3,4,6,8]]
write('row_repetition.csv',reps)
assert reps[5]['d']==374 and reps[5]['source']=='megamath-web-pro' and reps[5]['row']=='1'
lines=[]
for lab in LABELS:
    for desc,g in [('all',agg),('without_row_5',rest),('only_row_5',one),('only_row_9',second),('exclude_high_repeat',trim)]:
        z=g[lab];z=z[z[:,0]>0];n=z[0,0];x=z[:,1]/z[:,0];p=z[:,4]/n;w=z[:,5]/z[:,0]
        d=x[1:513].argmax()+1;mx=x.argmax()
        records.append(dict(label=lab,group=desc,n=int(n),raw_peak_512=x[:513].argmax(),raw_hist_512=d,d_prob=p.argmax(),d_prob_hist=p[1:].argmax()+1,qk0=x[0],qk1=x[1],qk373=x[373],p373=p[373],p434=p[434],p0=p[0],p1=p[1],p_over512=p[513:].sum(),same=z[:,6].sum()/n,matched=(p*w).sum(),mean_d=(p*np.arange(len(p))).sum(),max_distance=len(x)-1,d_peak_all=mx,qk_peak=x[mx],n_peak=int(z[mx,0])))
        for j in range(1,1+len(z)//374):
            a=j*374
            if a>=len(z):break
            lines.append(dict(label=lab,group=desc,lag=a,n=int(z[a,0]),same=w[a],same_before=w[a-1],
                    raw_before=x[a-1],pre_before=z[a-1,2]/z[a-1,0],raw_exact=x[a],p_before=p[a-1],p_exact=p[a]))
write('leave_one_out.csv',records);write('multiples.csv',lines)
fig=Figure(1600,1170)
fig.header('相隔 374 个 token 的重复，如何影响 Q00 的曲线','验证样本敏感性',
           'MegaMath 验证行 1 的 15,872 个完整窗口中，相隔 374 位的 token 有 99.67% 同 ID。横轴均为 d = m - n。')
def graph(y,title,values,ymax,lo,hi,dx,nsteps,percent):
    fig.text(51,y,title,24,INK,'title')
    x0=112;x1=1535;y0=y+35;y1=y+215
    X=lambda d:x0+(d-lo)*(x1-x0)/(hi-lo)
    Y=lambda a:y1-(a/ymax)*(y1-y0)
    for ix in range(nsteps+1):
        v=ix*ymax/nsteps
        fig.line(x0,Y(v),x1,Y(v),GRID)
        fig.text(x0-10,Y(v),(f'{v:.1f}%' if percent else str(round(v))),17,TEXT,'num','r')
    for d in range(lo,hi+1,dx):
        fig.line(X(d),y0,X(d),y1,GRID);fig.text(X(d),y1+20,d,16,TEXT,'num','m')
    for j,(a,c,txt) in enumerate(values):
        arr=a[lo:hi+1]
        assert min(arr)>=0 and max(arr)<=ymax
        fig.line(910+300*j,y,948+300*j,y,c,3)
        fig.text(961+300*j,y,txt,19,c,'title')
        fig.path([(X(i),Y(a[i])) for i in range(lo,hi+1)],c,2.2 if hi>600 else 2.9)
        if hi<600:
            for i in range(lo,hi+1):fig.mark(X(i),Y(a[i]),c,4)
def same(g):
    x=g['L06Q00'];return 100*x[:,5]/x[:,0]
def p(g):
    x=g['L06Q00'];return 100*x[:,4]/x[0,0]
def score(g):
    x=g['L08Q00'][:3001];return x[:,1]/x[:,0]
graph(217,'A    当前 token 与历史位置同 ID 的比例',[(same(one),PEAK,'单看这条验证行'),(same(rest),LOCAL,'去掉这条验证行')],100,362,386,2,4,True)
graph(526,'B    第 6 层 Q00 的平均注意力权重',[(p(agg),GLOBAL,'全部 32 行'),(p(rest),LOCAL,'去掉这条验证行')],3,362,386,2,3,True)
graph(835,'C    第 8 层 Q00 的原始内积，含 NoPE',[(score(agg),GLOBAL,'全部 32 行'),(score(rest),LOCAL,'去掉这条验证行')],250,0,3000,250,5,False)
fig.text(45,1123,'d = 373 对应上一次重复之后的那个位置。剔除单行后仍有其他峰值，需结合各行自身的重复结构解读。',21,TEXT)
fig.save('repeat374.png')
