from torch import nn

from .rms_norm import RMSNorm
from .swiglu_feed_forward import SwiGLUFeedForward


class DecoderBlock(nn.Module):
    
    def __init__(self, dim, multiplier, multiple_of, dropout):
        super().__init__()
        self.ffn_norm = RMSNorm(dim * multiplier)
        self.ffn = SwiGLUFeedForward(dim, dim * multiplier, multiple_of, dropout)
        self.ffn_2 = nn.Linear(dim * multiplier, dim)

    def forward(self, x, mask=None):
        x = self.ffn_2(x) + self.ffn(self.ffn_norm(x))
        return x
