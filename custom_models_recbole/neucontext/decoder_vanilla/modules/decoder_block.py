from torch import nn

from .rms_norm import RMSNorm


class DecoderBlock(nn.Module):
    
    def __init__(self, dim, N):
        super().__init__()
        self.ffn_norm = RMSNorm(N * dim)
        self.ffn = nn.Linear(N * dim, dim)
        self.ffn_2 = nn.Linear(N * dim, dim)

    def forward(self, x, mask=None):
        x = self.ffn_2(x) + self.ffn(self.ffn_norm(x))
        return x
