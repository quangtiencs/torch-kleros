import torch, mpmath as mp
from kleros.layers.heads import _bounds
mp.mp.dps=30
for h in (0.05,0.1,0.125,0.15,0.2,0.25):
    worst={1:0,2:0,3:0}
    for c in torch.linspace(-6,0,61,dtype=torch.float64):
        r=mp.ncdf(mp.mpf(c.item())+h)-mp.ncdf(mp.mpf(c.item())-h)
        for pieces in (1,2,3):
            v=_bounds.integrate(_bounds.pdf,c-h,c+h,pieces=pieces) if pieces>1 else _bounds.integrate_around(_bounds.pdf,c,torch.tensor(h,dtype=torch.float64))
            worst[pieces]=max(worst[pieces],float(abs(mp.mpf(v.item())-r)/r))
    print(h,{k:'%.1e'%v for k,v in worst.items()})
