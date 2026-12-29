"""Pre-specified comparisons for a fixed angular grid, independent of training."""
from pathlib import Path
import csv, math
import numpy as np
from train.grid import SWEEP,recipe_grid
P=Path(__file__).resolve().parent
WINDOWS={'w512':512,**SWEEP}
CANDIDATES={'pi':math.pi,'pilot':3.43,'cos':3.657210,'cov':4.493409}
LOCAL=[0,1,2,4,5]
def tab(name,rows):
    with (P/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def grid(mode):
    u=np.tile(np.arange(16,dtype=float),(6,1))
    if mode!='w512':
        z=np.arange(78,87)/12
        u[LOCAL,:]=np.r_[np.arange(6),z[::-1] if mode=='r512' else z,8.]
        np.testing.assert_allclose(u[0],recipe_grid(mode)['local_equivalent_indices'],rtol=1e-15)
    return u,100000.**(-u/16.)
def candidates(mode):
    u,theta=grid(mode)
    x=WINDOWS[mode]*theta[0]
    rows=[]
    for name,c in CANDIDATES.items():
        i=np.argmin(abs(np.log(x/c)))
        rows.append(dict(mode=mode,window=WINDOWS[mode],rule=name,target=c,i=i,u=u[0,i],
                         theta=theta[0,i],x=x[i],x_over_pi=x[i]/math.pi))
    return rows
def main():
    table=[];targets=[]
    for m,w in WINDOWS.items():
        u,t=grid(m)
        targets.extend(candidates(m))
        for i in range(16):
            table.append(dict(mode=m,window=w,i=i,u=u[0,i],theta=t[0,i],period=2*np.pi/t[0,i],
                    x=w*t[0,i],x_over_pi=w*t[0,i]/np.pi,original_global_theta=t[3,i]))
    tab('grid.csv',table);tab('targets.csv',targets)
if __name__=='__main__':main()
