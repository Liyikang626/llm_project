"""Bundle the viewer and verify its numeric input and all per-layer charts."""
from prepare import P,rows
import json, hashlib
from PIL import Image
def bundle():
    models=json.loads((P/'coefficients.json').read_text())
    template=(P/'template.html').read_text()
    assert template.count('__PAYLOAD_JSON__')==1
    payload=json.dumps(models,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    assert '</script' not in payload
    (P/'index.html').write_text(template.replace('__PAYLOAD_JSON__',payload))
    pages=['# 图册索引','', '[单头交互图](index.html) · [逐频率参数](frequencies.csv) · [逐头峰值与原文分数](heads.csv)','',
           '各列均绘制 0–512，最后一列额外覆盖第 4 层全局注意力的 0–16,383。每张图含 12 个查询头与两对固定 token。','',
           '| 模型 | 第 1 层 | 第 2 层 | 第 3 层 | 第 4 层 | 第 5 层 | 第 6 层 | 第 4 层全程 |','|---|---|---|---|---|---|---|---|']
    for m,obj in models.items():
        links=[]
        for l in ['1','2','3','4','5','6','4_global']:
            leaf=f'figures/{m}/layer_{l}.png'
            with Image.open(P/leaf) as im:
                assert im.size==(4320,4452)
                im.verify()
            links.append('[全程]'+'('+leaf+')' if l.endswith('global') else '[L0'+l+']('+leaf+')')
        pages.append('| '+obj['label']+' | '+' | '.join(links)+' |')
    assert len(rows(P/'heads.csv'))==144*len(models)
    (P/'gallery.md').write_text('\n'.join(pages)+'\n')
    print('verified',len(models)*7,'charts')
if __name__=='__main__':bundle()
