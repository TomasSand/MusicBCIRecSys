import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from recbole.config import Config
from recbole.data import Interaction
from recbole.data.dataset import Dataset
from recbole.utils import InputType
from recbole.model.abstract_recommender import GeneralRecommender
from recbole.model.loss import BPRLoss
from recbole.model.init import xavier_normal_initialization
from positional_encodings.torch_encodings import PositionalEncoding1D


class NeuContextAttn(GeneralRecommender):

    input_type = InputType.PAIRWISE

    def __init__(self, config: Config, dataset: Dataset) -> 'NeuContextAttn':
        """
        Initialize the NeuContext model.

        Args:
            config (Config): Configuration for the model.
            dataset (Dataset): Dataset containing user and item information.
        
        Returns:
            NeuContext: An instance of the NeuContext model.
        """
        
        # Call the superclass constructor
        super(NeuContextAttn, self).__init__(config, dataset)

        # Get additional config
        self.embedding_size = config['neu_context']['embedding_size']
        self.contextual_factor_positional_encoding_size = config['neu_context']['context']['positional_encoding_size']
        self.contextual_factor_step = config['neu_context']['context']['step']

        # Get the positional encoding mapping
        self.build_positional_encoding(config)
        
        # Build the model
        self.build_model()
        
        # Define the loss function
        #? Use BPR loss based on contrastive context
        self.loss = BPRLoss()
        
        # Parameters initialization
        self.apply(xavier_normal_initialization)
    
    
    def build_positional_encoding(self, config: Config) -> None:
        """
        Build the positional encoding grid.
        
        Args:
            config (Config): Configuration for the model.
        """
        
        # Compute the number of bins for each contextual value
        n_bins = int(2 / self.contextual_factor_step)
        
        # Create the positional encoding grid scaled over the channels dimension
        positional_encoding_fn = PositionalEncoding1D(self.contextual_factor_positional_encoding_size)
        
        # Create an empty tensor to precompute the positional encoding grid
        dummy = torch.empty((1, n_bins, self.contextual_factor_positional_encoding_size))
        
        # Compute the positional encoding grid
        self.positional_encoding_grid = positional_encoding_fn(dummy).to(config['device']).squeeze(0)
    
    
    def build_model(self) -> None:
        """
        Build the NeuContext model.
        """
        
        # Define the user and item embeddings layers
        self.user_embedding = nn.Embedding(self.n_users, self.embedding_size)
        self.item_embedding = nn.Embedding(self.n_items, self.embedding_size)
        
        # Define the projection layer for K and V both for the user and item
        self.w_uk = nn.Linear(self.contextual_factor_positional_encoding_size * 3, self.embedding_size)
        self.w_uv = nn.Linear(self.contextual_factor_positional_encoding_size * 3, self.embedding_size)
        self.w_ik = nn.Linear(self.contextual_factor_positional_encoding_size * 4, self.embedding_size)
        self.w_iv = nn.Linear(self.contextual_factor_positional_encoding_size * 4, self.embedding_size)
    
    
    def positional_encoding_v1(self, v: torch.Tensor, a: torch.Tensor, d: torch.Tensor, s: torch.Tensor = None) -> torch.Tensor:
        """
        Compute the positional encoding for the given VAD(S) values.
        TODO Generalize this method to support more a dynamic number of contextual factors.

        Args:
            v (torch.Tensor): Valence value.
            a (torch.Tensor): Arousal value.
            d (torch.Tensor): Dominance value.
            s (torch.Tensor, optional): Sentiment score value. Defaults to None.

        Returns:
            torch.Tensor: The positional encoding tensor.
        """
        
        # Extract the first column of the tensors
        v = v[:, 0]
        a = a[:, 0]
        d = d[:, 0]
        s = s[:, 0] if s is not None else None
        
        # Ensure VADS values are in the range [0, 1]
        assert torch.all(v >= 0) and torch.all(v <= 1), "Valence value must be in the range [0, 1]"
        assert torch.all(a >= 0) and torch.all(a <= 1), "Arousal value must be in the range [0, 1]"
        assert torch.all(d >= 0) and torch.all(d <= 1), "Dominance value must be in the range [0, 1]"
        if s is not None:
            assert torch.all(s >= 0) and torch.all(s <= 1), "Sentiment score value must be in the range [0, 1]"
        
        # Get the bin indices for each contextual value
        v_binned = torch.round(v / self.contextual_factor_step).int()
        a_binned = torch.round(a / self.contextual_factor_step).int()
        d_binned = torch.round(d / self.contextual_factor_step).int()
        s_binned = torch.round(s / self.contextual_factor_step).int() if s is not None else None
        
        # Get the positional encoding for each contextual value
        pos_encoding_v = self.positional_encoding_grid[v_binned]
        pos_encoding_a = self.positional_encoding_grid[a_binned]
        pos_encoding_d = self.positional_encoding_grid[d_binned]
        pos_encoding_s = self.positional_encoding_grid[s_binned] if s_binned is not None else None
        
        # Concatenate the positional encodings
        if s_binned is None:
            pos_encodings = torch.cat((pos_encoding_v, pos_encoding_a, pos_encoding_d), dim=1)
        else:
            pos_encodings = torch.cat((pos_encoding_v, pos_encoding_a, pos_encoding_d, pos_encoding_s), dim=1)
        
        # Return the positional encoding
        return pos_encodings
    
    
    def positional_encoding_v2(self, t: torch.Tensor, embedding_dim: int, max_period: int = 10000) -> torch.Tensor:
        """
        Create sinusoidal embeddings for a batch of fractional timesteps,
        where each batch element has multiple associated timesteps.

        Args:
            t (torch.Tensor): A tensor of timestep values with shape (batch_size, num_timesteps), where each value is in [0, 1].
            embedding_dim (int): The dimensionality of the resulting embedding vector for each individual timestep. Must be an even number.
            max_period (int): The hyperparameter that controls the maximum wavelength.

        Returns:
            torch.Tensor: A tensor of embeddings with shape (batch_size, num_timesteps, embedding_dim).
        """
        
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"Input t must be a PyTorch tensor.")

        if t.dim() != 2:
            raise ValueError(
                f"Input tensor t must have 2 dimensions (batch_size, num_timesteps), "
                f"but has {t.dim()} dimensions."
            )

        if embedding_dim % 2 != 0:
            raise ValueError(
                f"embedding_dim must be an even number, but got {embedding_dim}"
            )

        # Compute half of the embedding dimension
        half_dim = embedding_dim // 2

        # Create the frequencies in a logarithmic scale (shape: [half_dim])
        exponent = torch.arange(half_dim, device=t.device) / half_dim
        freqs = torch.exp(-math.log(max_period) * exponent)

        # Compute the arguments for the sin and cos functions
        # t has shape (batch_size, num_timesteps)
        # Add a dimension for broadcasting with the frequencies
        # t.unsqueeze(-1) -> (batch_size, num_timesteps, 1)
        # freqs.unsqueeze(0) -> (1, half_dim)
        # The resulting 'args' will have shape (batch_size, num_timesteps, half_dim)
        args = (t * max_period).unsqueeze(-1) * freqs.unsqueeze(0)

        # Calcola e concatena gli embedding di seno e coseno sull'ultima dimensione
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

        return embedding


    def forward_user(self, user: torch.Tensor, user_context: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """
        Compute the contextualized user embeddings.

        Args:
            user (torch.Tensor): The user IDs.
            user_context (tuple[torch.Tensor, torch.Tensor, torch.Tensor]): The user context values (VAD).

        Returns:
            torch.Tensor: The contextualized user embeddings.
        """
        
        # Get the user embeddings
        e_u = self.user_embedding(user)
        
        # Merge the user context tensors into a single tensor.
        user_context_vad = torch.cat(user_context, dim=1)
        user_context_vad = user_context_vad[:, [0, 2, 4]]

        # Get the positional encoding for the user context
        # posVAD = self.positional_encoding_v1(*user_context)
        posVAD = self.positional_encoding_v2(user_context_vad, self.contextual_factor_positional_encoding_size)
        posVAD = posVAD.view(posVAD.shape[0], -1)
        
        # Define the user query as the user embedding
        q_u = e_u
        
        # Define the user key as the projection of the concatenated positional encoding of the VAD values
        k_u = self.w_uk(posVAD)
        
        # Define the user value as the projection of the concatenated positional encoding of the VAD values
        v_u = self.w_uv(posVAD)
        
        # Compute the embeddings for the contextualized user
        e_cu = F.scaled_dot_product_attention(q_u, k_u, v_u)
        
        # Return the contextualized user embeddings
        return e_cu
    
    
    def forward_item(self, item: torch.Tensor, item_context: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """
        Compute the contextualized item embeddings.

        Args:
            item (torch.Tensor): The item IDs.
            item_context (tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]): The item context values (VADS).

        Returns:
            torch.Tensor: The contextualized item embeddings.
        """

        # Get the item embeddings
        e_i = self.item_embedding(item)

        # Merge the item context tensors into a single tensor.
        item_context_vads = torch.cat(item_context, dim=1)
        item_context_vads = item_context_vads[:, [0, 2, 4, 6]]

        # Get the positional encoding for the item context
        # posVADS = self.positional_encoding_v1(*item_context)
        posVADS = self.positional_encoding_v2(item_context_vads, self.contextual_factor_positional_encoding_size)
        posVADS = posVADS.view(posVADS.shape[0], -1)
        
        # Define the item query as the item embedding
        q_i = e_i
        
        # Compute the item key as the projection of the concatenated positional encoding of the VADS values
        k_i = self.w_ik(posVADS)
        
        # Compute the item value as the projection of the concatenated positional encoding of the VADS values
        v_i = self.w_iv(posVADS)
        
        # Compute the embeddings for the contextualized item
        e_ci = F.scaled_dot_product_attention(q_i, k_i, v_i)
        
        return e_ci
    
    
    def predict(self, interaction: Interaction) -> torch.Tensor:
        """
        Predict the scores for the given interactions.

        Args:
            interaction (Interaction): The interaction data containing user and item information.

        Returns:
            torch.Tensor: The predicted scores for the interactions.
        """
        
        # Get the user and item IDs from the interaction
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]
        
        # Get the user and item contexts
        user_context = interaction['user_v'], interaction['user_a'], interaction['user_d']
        item_context = interaction['track_v'], interaction['track_a'], interaction['track_d'], interaction['track_stsc']
        
        # Get the contextualized user embeddings
        e_cu = self.forward_user(user, user_context)
        
        # Get the contextualized item embeddings
        e_ci = self.forward_item(item, item_context)
        
        # Get the final scores
        scores = torch.mul(e_cu, e_ci).sum(dim=1)
        
        # Return the scores
        return scores


    def full_sort_predict(self, interaction):
        raise NotImplementedError("The full_sort_predict method is not implemented yet.")
    
    
    def calculate_loss(self, interaction: Interaction) -> torch.Tensor:
        """
        Calculate the loss for the given interactions.

        Args:
            interaction (Interaction): The interaction data containing user and item information.

        Returns:
            torch.Tensor: The calculated loss for the interactions.
        """
        
        # Get the user and item IDs from the interaction
        user = interaction[self.USER_ID]
        pos_item = interaction[self.ITEM_ID]
        neg_item = interaction[self.NEG_ITEM_ID]
        
        # Get positive and negative contexts
        user_context = interaction['user_v'], interaction['user_a'], interaction['user_d']
        pos_item_context = interaction['track_v'], interaction['track_a'], interaction['track_d'], interaction['track_stsc']
        neg_item_context = interaction['neg_track_v'], interaction['neg_track_a'], interaction['neg_track_d'], interaction['neg_track_stsc']
        
        # Get the contextualized user embeddings
        e_cu = self.forward_user(user, user_context)
        
        # Get the contextualized item embeddings
        e_ci = self.forward_item(pos_item, pos_item_context)
        e_cin = self.forward_item(neg_item, neg_item_context)
        
        # Compute the scores for the positive and negative items
        pos_item_score = torch.mul(e_cu, e_ci).sum(dim=1)
        neg_item_score = torch.mul(e_cu, e_cin).sum(dim=1)
        
        # Compute the BPR loss
        loss = self.loss(pos_item_score, neg_item_score)
        
        # Return the loss
        return loss
