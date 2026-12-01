# pylint: disable = R0801, E1102, W0221, C0103, W0613, W0235
from typing import Any, List

import torch
from pandas import DataFrame
from torch import nn, Tensor
from torch.nn import Module
from torch.nn.init import xavier_normal_

from warprec.recommenders.base_recommender import IterativeRecommender
from warprec.recommenders.losses import BPRLoss
from warprec.data.dataset import Interactions, Sessions
from warprec.utils.registry import model_registry

from custom_models.vanilla.modules.multi_directional_ropes import MultiDirectionalRoPE


@model_registry.register(name="NeuContextVanillaNoRope")
class NeuContextVanillaNoRope(IterativeRecommender):
    """Implementation of NeuContextVanilla adapted for WarpRec framework.

    This model does not use multi-directional Rotational Positional Embeddings (RoPE)
    and instead relies on standard embedding techniques to incorporate contextual
    information (VAD and VADS) into user and item embeddings for recommendation.

    Args:
        params (dict): Model parameters.
        *args (Any): Variable length argument list.
        device (str): The device used for tensor operations.
        seed (int): The seed to use for reproducibility.
        info (dict): The dictionary containing dataset information.
        **kwargs (Any): Arbitrary keyword arguments.

    Raises:
        ValueError: If essential values like 'users' or 'items' are not passed
                    through the info dict.

    Attributes:
        embedding_size (int): The dimension of user and item embeddings.
        rope_max_seq_len (int): The maximum sequence length for RoPE.
        rope_base (float): The base value for RoPE.
        rope_interleaved (bool): Wether or not to use interleaved RoPE.
        batch_size (int): The batch size used for training.
        weight_decay (float): The value of weight decay used in the optimizer.
        epochs (int): The number of training epochs.
        learning_rate (float): The learning rate value.
    """
    
    embedding_size: int
    rope_max_seq_len: int
    rope_base: float
    rope_interleaved: bool
    batch_size: int
    weight_decay: float
    epochs: int
    learning_rate: float
    
    def __init__(
        self,
        params: dict,
        interactions: Interactions,
        *args: Any,
        device: str = "cpu",
        seed: int = 42,
        info: dict = None,
        **kwargs: Any,
    ):
        super().__init__(params, interactions, device=device, seed=seed, *args, **kwargs)
        self._name = "NeuContextVanillaNoRope"
        
        #! DEL self.item_mapping: dict = info.get("item_mapping", None)
        self.n_users: int = info.get("users", None)
        self.n_items: int = info.get("items", None)
        if not self.n_users or not self.n_items:
            raise ValueError(
                "Both 'users' and 'items' must be provided to initialize the model."
            )
            
        # Initialize item and user embeddings
        self.user_embedding = nn.Embedding(self.n_users, self.embedding_size)
        self.item_embedding = nn.Embedding(self.n_items, self.embedding_size)

        # Create the multi-directional RoPE layers
        # self.rope_multi_dim_3 = MultiDirectionalRoPE(
        #     dim=self.embedding_size,
        #     num_directions=3,
        #     max_seq_len=self.rope_max_seq_len,
        #     base=self.rope_base,
        #     interleaved=self.rope_interleaved
        # )
        # self.rope_multi_dim_4 = MultiDirectionalRoPE(
        #     dim=self.embedding_size,
        #     num_directions=4,
        #     max_seq_len=self.rope_max_seq_len,
        #     base=self.rope_base,
        #     interleaved=self.rope_interleaved
        # )

        # # Create the user_context lookup
        # self.user_vad: DataFrame = kwargs.get("users_vad", None)
        # if self.user_vad is None:
        #     raise ValueError("users_vad must be provided by callback.")

        # # Create the item_context lookup
        # self.items_vads: DataFrame = kwargs.get("items_vads", None)
        # if self.items_vads is None:
        #     raise ValueError("items_vads must be provided by callback.")
        
        # # Preload context data into tensors for faster access
        # self._prepare_context_lookups()
        
        # Initialize weights
        self.apply(self._init_weights)
        self.loss = BPRLoss()
        
        self.to(self._device)
    
    def _init_weights(self, module: Module):
        """Initialize the weights of the model using Xavier normal initialization.
        
        Args:
            module (Module): The module whose weights will be initialized.
        """
        if isinstance(module, nn.Embedding):
            xavier_normal_(module.weight.data)
    
    # def _prepare_context_lookups(self) -> None:
    #     """Prepare optimized tensors for fast access to contextual data.
        
    #     This function converts pandas dataframes into pre-allocated tensors for more efficient
    #     access during training and prediction phases. This significantly improves computational
    #     performance by avoiding repeated dataframe lookups.
    #     """
    #     # Convert dataframes to tensors for fast access
    #     self.user_vad_tensor = torch.tensor(self.user_vad[['v:float', 'a:float', 'd:float']].values, dtype=torch.float, device=self._device)
    #     self.items_vads_tensor = torch.tensor(self.items_vads[['v:float', 'a:float', 'd:float', 'stsc:float']].values, dtype=torch.float, device=self._device)

    # def _get_batch_user_context(self, user_ids: Tensor) -> Tensor:
    #     """Retrieve context vectors for a batch of users using tensor indexing.
        
    #     Args:
    #         user_ids (Tensor): Tensor of user IDs.
            
    #     Returns:
    #         Tensor: Tensor of context vectors for the specified users.
    #     """
    #     return self.user_vad_tensor[user_ids]
    
    # def _get_batch_item_context(self, item_ids: Tensor) -> Tensor:
    #     """Retrieve context vectors for a batch of items using tensor indexing.
        
    #     Args:
    #         item_ids (Tensor): Tensor of item IDs.
            
    #     Returns:
    #         Tensor: Tensor of context vectors for the specified items.
    #     """
    #     return self.items_vads_tensor[item_ids.clamp(min=0)]
    
    def _get_contextualized_user_embedding(self, user_ids: Tensor, user_contexts: Tensor) -> Tensor:
        """Compute the contextualized user embeddings.
        
        This method applies multi-directional Rotational Positional Embeddings (RoPE)
        to incorporate VAD emotional context into user embeddings.
        
        Args:
            user_ids (Tensor): Tensor of user IDs.
            user_contexts (Tensor): Tensor of VAD context values.

        Returns:
            Tensor: Contextualized user embeddings.
        """
        e_u = self.user_embedding(user_ids)
        return e_u  # No RoPE applied
        # return self.rope_multi_dim_3(e_u, positions=user_contexts)

    def _get_contextualized_item_embedding(self, item_ids: Tensor, item_contexts: Tensor) -> Tensor:
        """Compute the contextualized item embeddings.
        
        This method applies multi-directional Rotational Positional Embeddings (RoPE)
        to incorporate VADS emotional context into item embeddings.
        
        Args:
            item_ids (Tensor): Tensor of item IDs.
            item_contexts (Tensor): Tensor of VADS context values.
            
        Returns:
            Tensor: Contextualized item embeddings.
        """
        e_i = self.item_embedding(item_ids.clamp(min=0))
        return e_i  # No RoPE applied
        # return self.rope_multi_dim_4(e_i, positions=item_contexts)
    
    def get_dataloader(self, interactions: Interactions, sessions: Sessions, **kwargs):
        """Create a dataloader for training the model.
        
        Args:
            interactions (Interactions): The user-item interactions dataset.
            sessions (Sessions): The sessions dataset (not used in this model).
            **kwargs: Additional keyword arguments.
            
        Returns:
            DataLoader: A dataloader that yields batches of (user, positive_item, negative_item).
        """
        return interactions.get_pos_neg_dataloader(self.batch_size)
    
    def train_step(self, batch: List[Tensor], *args, **kwargs):
        """Perform a single training step.
        
        This method processes a batch of data to compute the BPR loss between positive
        and negative samples, incorporating contextual information for both users and items.
        
        Args:
            batch (List[Tensor]): A batch of data containing the tensor (user, positive_item, negative_item).
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.
            
        Returns:
            Tensor: The computed BPR loss.
        """
        user, pos_item, neg_item = [x.to(self._device) for x in batch]
        
        # Retrieve contexts for users and items using pre-loaded tensor lookups
        # user_context = self._get_batch_user_context(user)
        # pos_item_context = self._get_batch_item_context(pos_item)
        # neg_item_context = self._get_batch_item_context(neg_item)
        user_context =  None
        pos_item_context = None
        neg_item_context = None
        
        # Compute scores and loss
        pos_scores = self.forward(user, pos_item, user_context, pos_item_context)
        neg_scores = self.forward(user, neg_item, user_context, neg_item_context)
        loss: Tensor = self.loss(pos_scores, neg_scores)
        
        return loss
    
    def forward(
        self,
        user_ids: Tensor,
        item_ids: Tensor,
        user_contexts: Tensor,
        item_contexts: Tensor,
    ) -> Tensor:
        """Forward pass for computing recommendation scores.
        
        Args:
            user_ids (Tensor): Tensor of user IDs.
            item_ids (Tensor): Tensor of item IDs.
            user_contexts (Tensor): Tensor of VAD context values for users.
            item_contexts (Tensor): Tensor of VADS context values for items.
            
        Returns:
            Tensor: Recommendation scores for the user-item pairs.
        """
        e_cu = self._get_contextualized_user_embedding(user_ids, user_contexts)
        e_ci = self._get_contextualized_item_embedding(item_ids, item_contexts)
        
        scores = torch.mul(e_cu, e_ci).sum(dim=1)
        return scores

    @torch.no_grad()
    def predict_full(
        self,
        train_batch: Tensor,
        user_indices: Tensor,
        user_seq: Tensor,
        seq_len: Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Tensor:
        """Generate full prediction matrix for a batch of users against all items.

        This method computes recommendation scores for all provided users against 
        the entire item catalog, incorporating contextual information for both 
        users and items. It uses a precomputed cache of item embeddings for 
        efficiency.

        Args:
            train_batch (Tensor): The train batch of user interactions.
            user_indices (Tensor): The batch of user indices.
            user_seq (Tensor): Padded sequences of item IDs for users to predict for.
            seq_len (Tensor): Actual lengths of these sequences, before padding.
            *args (Any): List of arguments.
            **kwargs (Any): The dictionary of keyword arguments.

        Returns:
            Tensor: The score matrix {user x item}.
        """     
        raise NotImplementedError("Full prediction is not implemented for NeuContextVanillaNoRope.")
        # Retrieve user contexts using vectorized indexing
        all_user_contexts = self._get_batch_user_context(user_indices)
        
        # Get contextualized user embeddings
        all_user_emb = self._get_contextualized_user_embedding(user_indices, all_user_contexts)
        
        # Get all items indices and contexts
        all_item_indices = torch.arange(self.n_items, device=self._device)
        all_item_contexts = self._get_batch_item_context(all_item_indices)
        
        # Get contextualized item embeddings
        all_item_emb_expanded = self._get_contextualized_item_embedding(all_item_indices, all_item_contexts)
        
        # Calculate scores using matrix multiplication
        predictions = torch.matmul(all_user_emb, all_item_emb_expanded.t())
        
        # Masking interaction already seen in train
        predictions[train_batch != 0] = -torch.inf
        return predictions
    
    @torch.no_grad()
    def predict_sampled(
        self,
        train_batch: Tensor,
        user_indices: Tensor,
        item_indices: Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Tensor:
        """Generate predictions for a batch of users against specific candidate items.

        This method computes predictions for a batch of users against a batch of
        candidate items, considering their contextual embeddings. Unlike predict_full,
        this method calculates embeddings for a specific subset of items on the fly.

        Args:
            train_batch (Tensor): The train batch of user interactions.
            user_indices (Tensor): The batch of user indices.
            item_indices (Tensor): The batch of item indices.
            *args (Any): List of arguments.
            **kwargs (Any): The dictionary of keyword arguments.

        Returns:
            Tensor: The score matrix {user x pad_seq}.
        """
        # Retrieve user contexts using vectorized indexing
        # all_user_contexts = self._get_batch_user_context(user_indices)
        all_user_contexts = None
        
        # Get contextualized user embeddings
        all_user_emb = self._get_contextualized_user_embedding(user_indices, all_user_contexts)

        # Handle item indices and contexts
        valid_item_indices = item_indices.clamp(min=0)
        
        # Get tensor shapes
        batch_size, seq_length = valid_item_indices.shape
        
        # Flatten tensors for embedding and context retrieval
        valid_item_indices_flat = valid_item_indices#!.view(-1)
        # item_contexts = self._get_batch_item_context(valid_item_indices_flat)
        item_contexts = None
        
        # Get flattened contextualized item embeddings
        all_item_emb_flat = self._get_contextualized_item_embedding(valid_item_indices_flat, item_contexts)
        
        # Reshape embeddings back to original form
        #! embedding_dim = all_item_emb_flat.shape[-1]
        #! all_item_emb_expanded = all_item_emb_flat.view(batch_size, seq_length, embedding_dim)
        
        # Unsqueeze user embeddings for batch matrix multiplication
        #! all_user_emb_expanded = all_user_emb.unsqueeze(1)
        
        # Calculate scores using batch matrix multiplication
        #! predictions = torch.bmm(all_user_emb_expanded, all_item_emb_expanded.transpose(1, 2)).squeeze(1)
        predictions = torch.einsum(
            "bi,bji->bj", all_user_emb, all_item_emb_flat
        )
        
        # Mask padded indices
        predictions[item_indices == -1] = -torch.inf
        return predictions
