import torch
from torch import nn


class MultiDirectionalRoPE(nn.Module):
    """
    Applies RoPE to encode N independent positional coordinates within a single embedding vector.

    The embedding vector of dimension `dim` is divided into `num_directions` (N) orthogonal subspaces (non-overlapping blocks).
    Each subspace is rotated based on the corresponding positional coordinate.

    Args:
        dim (int): Total dimension of the embedding vector. Must be divisible by `num_directions`.
        num_directions (int): The number of directions/positional coordinates (N) to encode.
        max_seq_len (int): Maximum positional context to scale the coordinates. Represents the "length" of each axis.
        base (int): The base for calculating rotation frequencies.
    """

    def __init__(self, dim: int, num_directions: int, max_seq_len: int = 4096, base: int = 10_000, interleaved: bool = False) -> None:
        super().__init__()

        if dim % num_directions != 0:
            raise ValueError(
                f"The total dimension ({dim}) must be divisible by "
                f"the number of directions ({num_directions})."
            )
        
        subspace_dim = dim // num_directions
        if subspace_dim % 2 != 0:
            raise ValueError(
                f"The dimension of each subspace ({subspace_dim}) must be even."
            )

        self.dim = dim
        self.num_directions = num_directions
        self.subspace_dim = subspace_dim
        self.max_seq_len = max_seq_len
        self.base = base
        self.interleaved = interleaved
        self.rope_init()

    def rope_init(self):
        # Frequencies are defined for the entire embedding space
        theta = 1.0 / (
            self.base
            ** (torch.arange(0, self.dim, 2).float() / self.dim)
        )
        self.register_buffer("theta", theta, persistent=False)


    def forward(self, x: torch.Tensor, *, positions: torch.Tensor) -> torch.Tensor:
        """
        Apply multi-directional rotation.

        Args:
            x (torch.Tensor): Input tensor with shape ``[batch_size, dim]``.
            positions (torch.Tensor): Tensor with N positional coordinates
                for each vector. Shape: ``[batch_size, num_directions]``.

        Returns:
            torch.Tensor: Output tensor with shape ``[batch_size, dim]``.
        """
        batch_size = x.shape[0]

        # Isolate the orthogonal subspaces by reshaping the input
        # From [b, d] to [b, N, d_subspace]
        x_subspaces = x.float().reshape(batch_size, self.num_directions, self.subspace_dim)

        # Scale the N positional coordinates
        scaled_pos = positions * (self.max_seq_len - 1)

        # Reshape the frequencies to align them with the subspaces
        # From [d/2] to [N, d_subspace/2]
        if self.interleaved:
            theta_subspaces = self.theta.reshape(-1, self.num_directions).T
        else:
            theta_subspaces = self.theta.reshape(self.num_directions, self.subspace_dim // 2)

        # Calculate angles for each coordinate in its subspace
        # positions [b, N] and theta_subspaces [N, d_sub/2] -> angles [b, N, d_sub/2]
        idx_theta = torch.einsum("bn,nd->bnd", scaled_pos, theta_subspaces)

        # Calculate sine and cosine
        cos_vals = torch.cos(idx_theta)
        sin_vals = torch.sin(idx_theta)
        rope_vals = torch.stack([cos_vals, sin_vals], dim=-1)

        # Reshape x subspaces in pairs for rotation
        # From [b, N, d_sub] to [b, N, d_sub/2, 2]
        x_pairs = x_subspaces.reshape(batch_size, self.num_directions, -1, 2)

        # Apply rotation to each subspace with its coordinate
        x_out = torch.stack(
            [
                x_pairs[..., 0] * rope_vals[..., 0]
                - x_pairs[..., 1] * rope_vals[..., 1],
                x_pairs[..., 1] * rope_vals[..., 0]
                + x_pairs[..., 0] * rope_vals[..., 1],
            ],
            -1,
        )

        # Restore the original shape by combining the rotated subspaces
        x_out = x_out.flatten(1)
        return x_out.type_as(x)
