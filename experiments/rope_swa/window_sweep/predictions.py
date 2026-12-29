"""Window-only predictions computed before inspecting the new checkpoints."""
from pathlib import Path
import csv,math
import numpy as np

P = Path(__file__).resolve().parent
WINDOWS = (128,256,384,512,768,1024,1536,2048)
SWA = (1,2,3,5,6)
SPECIAL = (384,768,1536)
CANDIDATES = {'half':math.pi, 'cos':3.657210, 'cov':4.493409}
THETA = np.array([100000.**(-i/16) for i in range(16)])
K = 16/math.log(100000.)

def tab(file,rows):
    with (P/file).open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def predictions(w):
    out = dict(window=w)
    for key,c in CANDIDATES.items():
        real = K*math.log(w/c)
        out[key+'_continuous'] = real
        out[key+'_round'] = math.floor(real+0.5)
    x = w*THETA
    a = .5 + np.sin(2*x)/(4*x) - (np.sin(x)/x)**2
    # After centering the interval at zero the covariance is diagonal.
    b = .5 + np.sin(x)/(2*x) - (np.sin(x/2)/(x/2))**2
    d = .5 - np.sin(x)/(2*x)
    band, = np.flatnonzero((x>math.pi)&(x<2*math.pi))
    out.update(half_admissible=int(np.flatnonzero(x<=math.pi)[0]),
               cos_grid=int(a.argmax()),cov_grid=int(np.maximum(b,d).argmax()),
               band=int(band), fixed=7)
    return out

if __name__=='__main__':
    tab('predictions.csv',[predictions(w) for w in WINDOWS])
