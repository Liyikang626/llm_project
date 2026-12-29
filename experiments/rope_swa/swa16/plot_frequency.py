"""Summarize the 16 frequency indices of four models on one shared scale."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from analysis import ROOT, DATA, MODES, read, write
from plot_loss import font, COLOR, LABEL, INK, SUB, RULE, SCALE as S


def collect(modes):
    measurements = {}
    for m in modes:
        C = np.full((6,12,16),np.nan)
        for row in read(DATA/m/'rope.csv'):
            C[int(row['layer'])-1,int(row['head']),int(row['i'])] = float(row['C'])
        measurements[m] = C
    return measurements


def plot(values,path):
    width,height = 1912,1460
    img = Image.new('RGB',(S*width,S*height),'white')
    draw = ImageDraw.Draw(img)
    def txt(x,y,text,face='cn',size=20,fill=INK,anchor='lm'):
        draw.text((S*x,S*y),text,font=font(face,size),fill=fill,anchor=anchor)
    def rect(x0,y0,x1,y1,fill):
        draw.rectangle((x0*S,y0*S,x1*S,y1*S),fill=fill)
    def val_label(v):
        return f'{v:.1f}' if v>=1 else f'{v:.2f}'
    def tint(val):
        z = max(0.,min(1.,np.log1p(val)/np.log1p(limit)))
        a=np.array([243,249,249])
        mid=np.array([157,217,209])
        b=np.array([0,86,84])
        color=a+(mid-a)*(z*2) if z<.5 else mid+(b-mid)*((z-.5)*2)
        return tuple(np.rint(color).astype(int)),('#ffffff' if color[1]<140 else INK)
    limit=max(np.nanmax(v.mean(axis=1)) for v in values.values())
    txt(43,49,'六层频率分布与 i=7 的振幅','bold',35)
    txt(43,99,'每格为相同层、相同频率的 12 个头的 C 均值。橙色下划线标出该行最大值，短横线表示该频率未使用。','cn',21,SUB)
    txt(1860,50,'0.1B    /    SWA 512    /    32 ROWS','strong',20,SUB,'rm')
    txt(1368,98,'C','strong',19)
    for j in range(195):
        rect(1399+j*2,91,1401+j*2,104,tint(np.expm1(np.log1p(limit)*j/194))[0])
    txt(1399,120,'0','mono',15,SUB)
    txt(1789,120,f'{limit:.1f}','mono',15,SUB,'rm')
    rect(40,146,1870,187,'#eef3f7')
    txt(57,166,'层','bold',18)
    txt(146,166,'模型','bold',18)
    start,cell=350,80
    for i in range(16):
        x=start+cell*i
        if i==7: rect(x,146,x+cell-1,187,'#f8ddb6')
        txt(x+cell//2,167,f'i={i}','strong',18,anchor='mm')
    txt(1688,166,'前 8 占比','bold',17,anchor='mm')
    txt(1806,166,'i=7 最强','bold',17,anchor='mm')
    rows=[]
    for l in range(6):
        top=193+l*186
        if l==3: rect(40,top,1870,top+168,'#f0f2fb')
        txt(54,top+62,f'L{l+1}','heavy',28)
        txt(54,top+101,'Global' if l==3 else 'SWA','strong',16,SUB)
        for k,(m,mat) in enumerate(values.items()):
            coeff=mat[l]
            v=np.sum(coeff,axis=0)/12
            y=top+k*42
            txt(146,y+21,LABEL[m],'bold',18,COLOR[m])
            for i,c in enumerate(v):
                x=start+i*cell
                if np.isnan(c):
                    rect(x+1,y+1,x+cell-1,y+40,'#f6f8f9')
                    txt(x+cell//2,y+21,'–','mono',18,'#abb4ba','mm')
                else:
                    bg,fg=tint(c)
                    rect(x+1,y+1,x+cell-1,y+40,bg)
                    txt(x+cell//2,y+21,val_label(c),'strong' if i==7 else 'mono',18,fg,'mm')
                if i==np.nanargmax(v): rect(x+1,y+37,x+cell-1,y+40,'#ff9d38')
            peak7=int((np.nanargmax(coeff,axis=-1)==7).sum())
            ratio=v[:8].sum()/np.nansum(v)
            txt(1688,y+21,f'{ratio*100:.1f}%','mono',18,SUB,'mm')
            txt(1806,y+21,f'{peak7:2}/12','strong',18,INK,'mm')
            rows.append([m,l+1,*['' if np.isnan(x) else x for x in v],ratio,peak7])
        rect(40,top+176,1870,top+176,RULE)
    txt(43,1342,'前 8 占比 = 该层 i=0–7 的 C 之和 / 全部 C 之和。新模型的局部层只旋转 8 个频率，因此占比固定为 100%。','cn',20,SUB)
    txt(43,1382,'最后一列统计每个头内 C 最大值位于 i=7 的头数。各行共用 log(1+C) 色阶，数值为原始振幅。','cn',20,SUB)
    txt(43,1422,'C 在各头内部先对所有可见位置对的 A、B 分别求平均，再计算模长。图中最后一步才跨头取均值。','cn',20,SUB)
    path.parent.mkdir(parents=True,exist_ok=True)
    img.save(path)
    return rows


if __name__=='__main__':
    rows=plot(collect(MODES),ROOT/'figures/frequency.png')
    write(DATA/'frequency_by_layer.csv',['model','layer',*[f'mean_C_{i}' for i in range(16)],'share_0_7','heads_peak_7'],rows)
