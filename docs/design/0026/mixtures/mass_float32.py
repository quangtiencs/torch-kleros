import torch
from kleros import _math
from proto import _around  # noqa
from kleros.layers.heads import _bounds
g=torch.Generator().manual_seed(0); n=200000
h=(0.25+0.75*torch.rand(n,generator=g,dtype=torch.float64)).float()
c=(-3*torch.rand(n,generator=g,dtype=torch.float64)).float()
cd,hd=c.double(),h.double()
ref=torch.special.ndtr(cd+hd)-torch.special.ndtr(cd-hd)
def err(v): return '%.1e'%((v.double()-ref).abs()/ref).max().item()
print('lib mass', err(_bounds.mass(c-h,c+h)))
print('torch ndtr', err(torch.special.ndtr(c+h)-torch.special.ndtr(c-h)))
print('erf', err(0.5*(torch.erf((c+h)/2**0.5)-torch.erf((c-h)/2**0.5))))
for P in (3,5,8):
    import proto; proto.GL_PIECES={torch.float32:P,torch.float64:P}
    print('GL',P, err(_around(_bounds.pdf,c,h)))
    proto.GL_PIECES={torch.float32:P,torch.float64:P}
    print('GL f64',P, '%.1e'%((_around(_bounds.pdf,cd,hd)-ref).abs()/ref).max().item())
