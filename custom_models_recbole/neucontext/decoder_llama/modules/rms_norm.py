import torch
from torch import nn


class RMSNorm(nn.Module):
    
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.eps = eps
        
    def forward(self, x):
        norm_x = x.norm(dim=-1, keepdim=True)
        return x / (norm_x / (x.shape[-1]**0.5) + self.eps) * self.scale
