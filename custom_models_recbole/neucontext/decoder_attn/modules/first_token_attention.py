import torch
from torch import nn


class FirstTokenAttention(nn.Module):
    """
    PyTorch module that calculates multi-head attention only for the first token of an input sequence.

    The first token acts as a 'query', while the entire sequence serves as 'key' and 'value'.
    """
    def __init__(self, embedding_dim: int, num_heads: int):
        """
        Initialize the module.

        Args:
            embedding_dim (int): The dimension of the token embeddings.
            num_heads (int): The number of heads for multi-head attention.
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads

        # Initialize the PyTorch MultiheadAttention layer.
        # batch_first=True expects input in the form (batch, seq, feature).
        self.mha = nn.MultiheadAttention(
            embed_dim=self.embedding_dim,
            num_heads=self.num_heads,
            batch_first=True
        )

    def forward(self, x: torch.Tensor):
        """
        Performs the attention calculation.

        Args:
            x (torch.Tensor): The input tensor with shape (batch_size, sequence_length, embedding_dim).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
            - attn_output (torch.Tensor): The attention output for the first token. Shape: (batch_size, 1, embedding_dim).
            - attn_weights (torch.Tensor): The attention weights. Shape: (batch_size, 1, sequence_length).
        """
        # The query is the first token, the key and value are the entire sequence.
        query = x[:, 0:1, :]
        key = x
        value = x

        # Calculate the attention output and weights.
        attn_output, attn_weights = self.mha(query, key, value)

        return attn_output, attn_weights
