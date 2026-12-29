"""Embed the public, aggregate coefficient tables in a self-contained HTML file."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data = {}
inputs = [
    ('data/summary.csv', {'baseline':'0.1B · 原始基线','full':'0.1B · Full','partial':'0.1B · Partial 对照'}),
    ('rope08/data/rope.csv', {'partial08':'0.8B · Partial'}),
    ('bias_swa/top3/frequencies.csv', lambda r: '偏置 · ' + r['model']),
    ('rope16_band07/probe/frequencies.csv', lambda r:'加密 · I'),
    ('drop78/frequencies.csv', {'drop78':'停转 · 7、8'}),
    ('window_sweep/frequencies.csv',lambda r:'窗口 · '+r['window']),
    ('dense_swa/frequencies.csv',lambda r:'频率扫描 · '+r['mode']),
]
for file, names in inputs:
    with (ROOT/file).open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r.get('sample','visible')!='visible':
                continue
            label=names(r) if callable(names) else names.get(r['model'])
            if not label:
                continue
            head=data.setdefault(label,{}).setdefault(r['layer'],{}).setdefault(r['head'],[])
            values=[int(r['i'])]+[float(r[k]) if r[k].lower() not in ('na','nan','') else None for k in ('theta','C','a','rho')]
            i,t,c,a,rho=values
            assert t>0 and c>=0 and (a is None or 0<a<=math.tau/t*1.0001)
            assert rho is None or 0<=rho<=1.0001
            assert all(row[0]!=i for row in head)
            head.append(values)
for label,ls in data.items():
    assert len(ls)==(20 if label.startswith('0.8B') else 6)
    for layer,hs in ls.items():
        assert len(hs)==(24 if len(ls)==20 else 12)
        for rs in hs.values():
            rs.sort()
html=(ROOT/'results/template.html').read_text(encoding='utf-8')
(ROOT/'results/heads.html').write_text(html.replace('__MEASUREMENTS__',json.dumps(data,allow_nan=False,ensure_ascii=False,separators=(',',':'))),encoding='utf-8')
print(len(data),'views,',sum(len(r) for ls in data.values() for hs in ls.values() for r in hs.values()),'frequency rows')
