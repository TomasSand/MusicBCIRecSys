from torch import nn

from .rms_norm import RMSNorm
from .swiglu_feed_forward import SwiGLUFeedForward


class DecoderBlock(nn.Module):
    
    def __init__(self, dim, hidden_dim, multiple_of, dropout):
        super().__init__()
        self.ffn_norm = RMSNorm(dim)
        self.ffn = SwiGLUFeedForward(dim, hidden_dim, multiple_of, dropout)

    def forward(self, x, mask=None):
        x = x + self.ffn(self.ffn_norm(x))
        return x
