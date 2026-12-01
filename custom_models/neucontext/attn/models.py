# pylint: disable = R0801, E1102
from typing import Any, List

import torch
from torch import nn, Tensor
from torch.nn import Module
from torch.nn.init import xavier_normal_

from warprec.data.dataset import Interactions, Sessions
from warprec.recommenders.base_recommender import IterativeRecommender
from warprec.recommenders.losses import BPRLoss
from warprec.utils.registry import model_registry


@model_registry.register(name="NeuContextAttn")
class NeuContextAttn(IterativeRecommender):
    """Implementation of NeuContextAttn model.
    """

    # Model hyperparameters
    embedding_size: int
    item_window_size: int
    num_heads: int
    dim_feedforward: int
    dropout: float
    influence_items: bool
    weight_decay: float
    batch_size: int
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
        self._name = "NeuContextAttn"

        # Get information from dataset info
        users = info.get("users", None)
        if not users:
            raise ValueError(
                "Users value must be provided to correctly initialize the model."
            )
        self.items = info.get("items", None)
        if not self.items:
            raise ValueError(
                "Items value must be provided to correctly initialize the model."
            )
        
        # Compute the full embedding size
        self.embedding_size *= self.num_heads

        #! Embeddings
        self.item_embedding = nn.Embedding(self.items + 1, self.embedding_size) #? CLS
        
        #! Get interactions history
        self.history = interactions._to_history()[0][:, :self.item_window_size].to(self._device)
        
        #! Build a Transformer Encoder
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embedding_size,
            nhead=self.num_heads,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            batch_first=True
        )
        
        # load item details from stash
        self.items_details = kwargs.get("items_details", None)
        self.imap = interactions._imap

        # Init embedding weights
        self.apply(self._init_weights)
        self.loss = BPRLoss()

        # Move to device
        self.to(self._device)

    def _init_weights(self, module: Module):
        """Internal method to initialize weights.

        Args:
            module (Module): The module to initialize.
        """
        if isinstance(module, nn.Embedding):
            xavier_normal_(module.weight.data)

    def get_dataloader(self, interactions: Interactions, sessions: Sessions, **kwargs):
        return interactions.get_pos_neg_dataloader(self.batch_size)
    
    def compute_user_representation_as_cls(self, user: Tensor) -> Tensor:
        """Compute user representation from history using CLS token.

        Args:
            user (Tensor): The tensor containing the user indexes.
            
        Returns:
            Tensor: The user representation.
        """
        
        #! Get user history
        user_history = self.history[user].clamp(min=0) # [batch_size, item_window_size]
        
        #! Check if influence_items is False
        if self.influence_items:
        
            #! Get item embeddings from history
            history_e = self.item_embedding(user_history) # [batch_size, item_window_size, embedding_size]
        
        else:
        
            #! Get item embeddings from history and detach them to prevent gradient flow
            history_e = self.item_embedding(user_history).clone().detach() # [batch_size, item_window_size, embedding_size]
        
        #! Get the CLS token embedding
        cls_token_embedding = self.item_embedding(torch.tensor([self.item_embedding.num_embeddings - 1], device=self._device)) # [1, embedding_size]
        
        #! Extend CLS token to batch size
        cls_token_embedding = cls_token_embedding.expand(history_e.size(0), -1, -1)
        
        #! Prepend CLS token to history embeddings
        history_e = torch.cat([cls_token_embedding, history_e], dim=1) # [batch_size, item_window_size + 1, embedding_size]
        
        #! Limit the sequence length to item_window_size
        history_e = history_e[:, :self.item_window_size, :] # [batch_size, item_window_size, embedding_size]
        
        #! Compute CLS token representation
        user_e = self.encoder_layer(history_e)[:, 0, :] # [batch_size, embedding_size]
        
        #! Return user representation
        return user_e

    def train_step(self, batch: Any, *args, **kwargs):
        user, pos_item, neg_item = [x.to(self._device) for x in batch]

        pos_item_score = self.forward(user, pos_item)
        neg_item_score = self.forward(user, neg_item)
        loss: Tensor = self.loss(pos_item_score, neg_item_score)

        return loss

    def forward(self, user: Tensor, item: Tensor) -> Tensor:
        """Forward pass of the BPR model.

        Args:
            user (Tensor): The tensor containing the user indexes.
            item (Tensor): The tensor containing the item indexes.

        Returns:
            Tensor: The predicted score for each pair of positive and negative items.
        """
        
        #! Compute user representation from history
        user_e = self.compute_user_representation_as_cls(user)
        
        # Get item embeddings
        item_e = self.item_embedding(item)

        return torch.mul(user_e, item_e).sum(dim=1)

    @torch.no_grad()
    def predict_full(
        self,
        train_batch: Tensor,
        user_indices: Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Tensor:
        """Prediction using the learned embeddings.

        Args:
            train_batch (Tensor): The train batch of user interactions.
            user_indices (Tensor): The batch of user indices.
            *args (Any): List of arguments.
            **kwargs (Any): The dictionary of keyword arguments.

        Returns:
            Tensor: The score matrix {user x item}.
        """
        # Retrieve embeddings
        user_embeddings = self.compute_user_representation_as_cls(user_indices)  # [1, embedding_size]
        item_e_all = self.item_embedding.weight  # [n_items, embedding_size]

        # Select only the embeddings in the current batch
        predictions = torch.matmul(
            user_embeddings, item_e_all.transpose(0, 1)
        )  # [batch_size, n_items]

        # Masking interaction already seen in train
        # predictions[train_batch != 0] = -torch.inf
        return predictions.to(self._device)

    @torch.no_grad()
    def predict_sampled(
        self,
        train_batch: Tensor,
        user_indices: Tensor,
        item_indices: Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Tensor:
        """Prediction of given items using the learned embeddings.

        Args:
            train_batch (Tensor): The train batch of user interactions.
            user_indices (Tensor): The batch of user indices.
            item_indices (Tensor): The batch of item indices.
            *args (Any): List of arguments.
            **kwargs (Any): The dictionary of keyword arguments.

        Returns:
            Tensor: The score matrix {user x pad_seq}.
        """
        #! Retrieve embeddings
        # NOTE: .clamp() is used for padded item_indices
        user_embeddings = self.compute_user_representation_as_cls(
            user_indices
        )  # [batch_size, embedding_size]
        candidate_item_embeddings = self.item_embedding(
            item_indices.clamp(min=0)
        )  # [batch_size, pad_seq, embedding_size]

        # Compute predictions efficiently
        predictions = torch.einsum(
            "bi,bji->bj", user_embeddings, candidate_item_embeddings
        )

        # Mask padded indices
        predictions[item_indices == -1] = -torch.inf
        return predictions.to(self._device)
    
    def add_to_history(self, item_ids: List[int]) -> int:
        """Add a new interaction to the user history.

        Args:
            user_id (int): The user ID.
            item_ids (List[int]): The item IDs.

        Returns:
            int: The user ID.
        """
        item_ids = item_ids[:self.item_window_size]
        internal_ids = [self.imap.get(external_id) for external_id in item_ids]
        internal_ids += [self.items for _ in range(self.item_window_size - len(item_ids))]
        self.history = torch.cat([self.history, torch.tensor([internal_ids], device=self._device)], dim=0)
        return self.history.size(0) - 1
    
    
    

    # def user_test(self, user: str = "anonymous", epoch: int = None):
        
    #     #! TEST compute user representation for a single user and get the sorted items list
    #     user_embeddings = self.compute_user_representation_as_cls(
    #         torch.tensor([-1], device=self._device)
    #     )  # [1, embedding_size]
    #     all_item_embeddings = self.item_embedding.weight  # [n_items, embedding_size]
    #     all_item_scores = torch.matmul(
    #         user_embeddings, all_item_embeddings.transpose(0, 1)
    #     ).squeeze(0)  # [n_items]
    #     sorted_item_indices = torch.argsort(all_item_scores, descending=True).cpu().numpy()[:20]  # Top 20 items indices
    #     # convert to external ids the id in the self.items_details
    #     self.items_details["id_int"] = self.items_details["id"].map(self.imap)
    #     # find items in self.items_details using sorted_item_indices in the external ids column
    #     #sorted_external_ids = self.items_details[self.items_details["id_int"].isin(sorted_item_indices)]["id"].tolist()[:20]
    #     sorted_external_ids = self.items_details.set_index('id_int').loc[sorted_item_indices].reset_index()[["id", "track_name", "artist_name"]]
    #     # recover the top 20 items title and artist from self.items_details
    #     #top_20_items = self.items_details[self.items_details["id"].isin(sorted_external_ids)][["id", "track_name", "artist_name"]]
    #     # save the recommendations to a file using this pattern: recommendations/tommaso_epoch_{self.current_epoch}.csv
    #     # ensure the recommendations folder exists
    #     os.makedirs(f"recommendations/{user}", exist_ok=True)
    #     # sorted_external_ids.to_csv(f"recommendations/tommaso_epoch_{self.current_epoch}.csv", index=False)
    #     sorted_external_ids.to_csv(f"recommendations/{user}/{f"epoch_{epoch}" if epoch is not None else "final"}.csv", index=False)
    #     #! --- TEST
