"""Diagnostic using the same proximal tracks and decoder with no trained weights."""
import cosets
from cosets import torch, FrozenDataset, ProximalCosetFlow, DEVICE, sys

class ZeroField(torch.nn.Module):
    def forward(self,a,b,theta,*args):
        return torch.zeros_like(theta)

class SpectralStarts(torch.nn.Module):
    def forward(self,a,b,theta,spectral):
        # Give the orthogonal track a spectral and a random candidate.
        size=len(theta)//2
        return torch.cat([spectral[:size],theta[:size]])

def fixed_model(d,name):
    assert name=='proximal_fixed'
    model=ProximalCosetFlow(train_flow=False)
    model.single=SpectralStarts()
    model.coset.network=ZeroField()
    model.stochastic.network=ZeroField()
    return model.eval().requires_grad_(False).to(DEVICE),0

if __name__=='__main__':
    cosets.get_model=fixed_model
    cosets.main(FrozenDataset[sys.argv[1].upper()],['proximal_fixed'],'noise')
