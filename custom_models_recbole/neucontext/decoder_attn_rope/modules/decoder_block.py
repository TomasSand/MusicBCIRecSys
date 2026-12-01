from torch import nn

from .rms_norm import RMSNorm
from .swiglu_feed_forward import SwiGLUFeedForward
from .first_token_attention import FirstTokenAttentionWithRoPE


class DecoderBlock(nn.Module):
    def __init__(self, dim, hidden_dim, multiple_of, dropout, n_heads):
        super().__init__()
        self.attn_norm = RMSNorm(dim)
        self.ffn_norm = RMSNorm(dim)
        self.first_token_attention = FirstTokenAttentionWithRoPE(dim, n_heads)
        self.ffn = SwiGLUFeedForward(dim, hidden_dim, multiple_of, dropout)

    def forward(self, x, mask=None):
        # Self-attention + residual
        x_attn, _ = self.first_token_attention(self.attn_norm(x))
        x = x[:, 0, :] + x_attn.squeeze()
        # Feed-forward + residual
        x = x + self.ffn(self.ffn_norm(x))
        return x
