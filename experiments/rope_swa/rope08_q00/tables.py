from summarize import *
s=read('summary.csv');g={r['label']:r for r in read('d1_minus_d0.csv')}
coeffs={(r['label'],int(r['i'])):r for r in read('coefficients.csv')}
def table(names,rows):
    return '\n'.join(['| '+' | '.join(names)+' |','|---|'+'---:|'*(len(names)-1)]+['| '+' | '.join(map(str,row))+' |' for row in rows])
def fmt(r,k,f='.2f'):return format(float(r[k]),f)
t={}
t['Q00']=table(['层','注意力','主频 $i$','峰距','$S(0)$','$S(1)$','旋转前差值','$\\Delta$','前一位权重','前一位第一'],[[r['label'][1:3],r['type'],r['i'],r['d_peak_512'],fmt(r,'qk0'),fmt(r,'qk1'),fmt(g[r['label']],'pre_raw','+.2f'),fmt(g[r['label']],'raw','+.2f'),fmt(r,'prev','.2%'),fmt(r,'prev_top','.2%')]for r in s if r['label'].endswith('Q00')])
t['KV']=table(['头','$C_6$','$a_6$','$C_7$','$a_7$','$S(0)$','$S(1)$','峰距','历史同 ID 排第一'],[[r['label'][3:],*[fmt(coeffs[r['label'],i],k) for i in [6,7] for k in ['C','a']],fmt(r,'qk0'),fmt(r,'qk1'),r['d_peak_512'],fmt(r,'same_top','.2%')]for r in s[:6]])
t['TERMS']=table(['距离 $d$','128 维合计','NoPE','RoPE','$i=6$','$i=7$','$i=9$','平均注意力'],[[r['d'],*[fmt(r,k) for k in ('raw','nope','rope','i6','i7','i9')],fmt(r,'prob','.3%')]for r in read('terms.csv') if r['label']=='L01Q01' and int(r['d']) in [0,1,16,34,203,248,493,512]])
t['EDIT']=table(['Q01 打分方式','历史内积峰距','65–384','448–512','平均距离','历史同 ID 权重'],[[m,r['d_other'],fmt(r,'p65_384','.2%'),fmt(r,'p448_512','.2%'),fmt(r,'mean_d'),fmt(r,'p_same','.2%')]for m,r in zip(['原模型','去掉 $i=6$','去掉 $i=7$','同时去掉 6、7','只对齐 6 的相位','只对齐 7 的相位','同时对齐 6、7','去掉 NoPE'],read('contrasts.csv')[:8])])
t['LOSS']=table(['操作','平均 NLL','相对原模型变化','配对 95% 区间','上升行数'],[[m,fmt(r,'nll','.6f'),fmt(r,'delta','+.6f'),fmt(r,'ci025','+.6f')+' 至 '+fmt(r,'ci975','+.6f'),r['increased']+'/12']for m,r in zip(['清零 Q00','清零 Q01','Q01 对齐 Q00 的 7 相位','Q01 对齐 Q00 的 6 相位','Q01 同时对齐 6、7 相位','Q01 屏蔽历史同 ID','Q01 屏蔽相邻对照位置'],read('loss.csv')[1:8])])
p=P/'README.md';src=p.read_text()
for k,v in t.items():
    start='<!-- '+k+' -->';end='<!-- /'+k+' -->'
    if start in src:src=src.split(start)[0]+start+'\n'+v+'\n'+end+src.split(end)[1]
    else:src=src.replace('__'+k+'_TABLE__',start+'\n'+v+'\n'+end)
p.write_text(src)
