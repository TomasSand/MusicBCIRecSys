import torch
from torch import nn

from rotary_embedding_torch import RotaryEmbedding


class FirstTokenAttentionWithRoPE(nn.Module):
    
    def __init__(self, embedding_dim: int, num_heads: int):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        
        # The dimension of the heads must be passed to RotaryEmbedding
        # because RoPE operates on pairs of features within each head.
        # However, lucidrains' implementation is flexible and accepts the total dimension.
        # head_dim = embedding_dim // num_heads
        
        # Initialize RoPE from the library
        self.rope = RotaryEmbedding(dim = embedding_dim)

        # Projection layers for Query, Key, Value
        # self.q_proj = nn.Linear(embedding_dim, embedding_dim, bias=False)
        # self.k_proj = nn.Linear(embedding_dim, embedding_dim, bias=False)
        # self.v_proj = nn.Linear(embedding_dim, embedding_dim, bias=False)

        # Multi-Head Attention layer
        self.mha = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            batch_first=True
        )

    def forward(self, x: torch.Tensor):
        batch_size, seq_len, _ = x.shape

        # Project the input to get Q, K, V
        # q = self.q_proj(x)
        # k = self.k_proj(x)
        # v = self.v_proj(x)
        
        q = x[:, 0:1, :]
        k = x
        v = x

        # Prepare Q and K for RoPE and MHA
        # The internal PyTorch MHA expects (B, num_heads, S, head_dim)
        # but the public MHA expects (B, S, D).
        # The RoPE library is more flexible. Let's apply it after
        # reorganizing the dimensions for the heads.
        
        # (B, S, D) -> (B, S, num_heads, head_dim) -> (B, num_heads, S, head_dim)
        # q = q.view(batch_size, seq_len, self.num_heads, -1).transpose(1, 2)
        # k = k.view(batch_size, seq_len, self.num_heads, -1).transpose(1, 2)

        # Apply RoPE to Q and K
        q_rotated = self.rope.rotate_queries_or_keys(q)
        k_rotated = self.rope.rotate_queries_or_keys(k)

        # Return to the original shape for PyTorch's MHA layer
        # (B, num_heads, S, head_dim) -> (B, S, D)
        # q_rotated = q_rotated.transpose(1, 2).reshape(batch_size, seq_len, -1)
        # k_rotated = k_rotated.transpose(1, 2).reshape(batch_size, seq_len, -1)
        
        # Perform attention using only the FIRST token as query
        # query_for_mha = q_rotated[:, 0:1, :]
        query_for_mha = q_rotated
        key_for_mha = k_rotated
        value_for_mha = v # Value is never rotated

        # 6. Calculate the attention
        attn_output, attn_weights = self.mha(
            query=query_for_mha,
            key=key_for_mha,
            value=value_for_mha
        )
        
        return attn_output, attn_weights
