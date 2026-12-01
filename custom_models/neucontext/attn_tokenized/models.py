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


@model_registry.register(name="NeuContextAttnTokenized")
class NeuContextAttnTokenized(IterativeRecommender):
    """Implementation of NeuContextAttnTokenized model.
    """

    # Model hyperparameters
    embedding_size: int
    token_size: int
    item_window_size: int
    num_heads: int
    dim_feedforward: int
    dropout: float
    influence_items: bool
    weight_decay: float
    batch_size: int
    epochs: int
    learning_rate: float
    use_v: bool
    use_a: bool
    use_d: bool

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
        self._name = "NeuContextAttnTokenized"

        # Get information from dataset info
        users = info.get("users", None)
        if not users:
            raise ValueError(
                "Users value must be provided to correctly initialize the model."
            )
        items = info.get("items", None)
        if not items:
            raise ValueError(
                "Items value must be provided to correctly initialize the model."
            )
        
        #! Get items VADS from stash
        if "items_vads" not in kwargs:
            raise ValueError(
                "Items VADs must be provided to correctly initialize the model."
            )
        self.items_vads = kwargs.get("items_vads")
        
        #! VAD usage flags
        self.use_v = self.use_v if hasattr(self, 'use_v') else True
        self.use_a = self.use_a if hasattr(self, 'use_a') else True
        self.use_d = self.use_d if hasattr(self, 'use_d') else True
        
        #! Calculate the number of active VAD factors
        self.num_vad_factors = sum([self.use_v, self.use_a, self.use_d])
        
        #! Embeddings
        self.item_embedding = nn.Embedding(items + 1, self.embedding_size * self.num_heads) #? CLS

        #! Token size
        self.token_embedding = nn.Embedding(6 + 1, self.token_size * self.num_heads) #? CLS
        
        #! Get interactions history
        self.history = interactions._to_history()[0][:, :self.item_window_size].to(self._device)
        
        #! Dynamically calculate the model dimension based on active VAD factors
        d_model = (self.embedding_size + self.num_vad_factors * self.token_size) * self.num_heads
        
        #! Build a Transformer Encoder
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=self.num_heads,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            batch_first=True
        )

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
    
    def get_vad_embeddings(self, item_ids: Tensor) -> Tensor:
        """
        Extracts VAD values for a batch of items based on active flags, 
        converts them to tokens, and returns their concatenated embeddings.
        """
        
        # # compute the unique track_id:token in self.items_vads dataframe
        # import pandas as pd
        # self.items_vads["track_id:token"].unique()
        
        # # 
        
        # Get VAD values for the given item IDs
        vads = self.items_vads.loc[item_ids.cpu().numpy()]
        
        # # get top 5 items with highest valence
        # top_5_valence = vads.nlargest(5, 'v:float')
        # # get bottom 5 items with lowest valence
        # bottom_5_valence = vads.nsmallest(5, 'v:float')
        
        # # use hdbscan python library on the VADS dataframe on the columns 'v:float', 'a:float' to cluster the items. save the figures
        # import hdbscan
        # clusterer = hdbscan.HDBSCAN(min_cluster_size=10)
        # clusters = clusterer.fit_predict(vads[['v:float', 'a:float']])
        # vads['cluster'] = clusters
        # # plot the clusters
        # plt.figure(figsize=(10, 8))
        # sns.scatterplot(data=vads, x='v:float', y='a:float', hue='cluster', palette='tab10', legend='full')
        # plt.title('HDBSCAN Clustering of Items based on VAD')
        # plt.savefig('hdbscan_vad_clustering.png')
        # plt.close()
        
        # # now using this file "<PROJECT_ROOT>/dataset/preprocessed/lastfm_umap24_user_study/lastfm_umap24_user_study.item_details",
        # # containing "id","track_name","artist_name", list the name of the songs in each cluster and put them into a dictionary having as keys the cluster ids
        # # the file is big, read it using pandas and save title and artist name
        # import pandas as pd
        # item_details = pd.read_csv("<PROJECT_ROOT>/dataset/preprocessed/lastfm_umap24_user_study/lastfm_umap24_user_study.item_details")
        # item_details = item_details.set_index('id')
        # cluster_songs = {}
        # for cluster_id in vads['cluster'].unique():
        #     if cluster_id == -1:
        #         continue
        #     cluster_items = vads[vads['cluster'] == cluster_id]
        #     songs = []
        #     for item_id in cluster_items.index:
        #         if item_id in item_details.index:
        #             track_name = item_details.loc[item_id, 'track_name']
        #             artist_name = item_details.loc[item_id, 'artist_name']
        #             songs.append(f"{track_name} by {artist_name}")
        #     cluster_songs[cluster_id] = songs
        
        # # use dbscan python library to do the same
        # from sklearn.cluster import DBSCAN
        # dbscan = DBSCAN(eps=0.01, min_samples=10)
        # db_clusters = dbscan.fit_predict(vads[['v:float', 'a:float']])
        # vads['db_cluster'] = db_clusters
        # # plot the clusters
        # plt.figure(figsize=(10, 8))
        # sns.scatterplot(data=vads, x='v:float', y='a:float', hue='db_cluster', palette='tab10', legend='full')
        # plt.title('DBSCAN Clustering of Items based on VAD')
        # plt.savefig('dbscan_vad_clustering.png')
        # plt.close()
        
        # # print the songs in each cluster
        # db_cluster_songs = {}
        # for cluster_id in vads['db_cluster'].unique():
        #     if cluster_id == -1:
        #         continue
        #     cluster_items = vads[vads['db_cluster'] == cluster_id]
        #     songs = []
        #     for item_id in cluster_items.index:
        #         if item_id in item_details.index:
        #             track_name = item_details.loc[item_id, 'track_name']
        #             artist_name = item_details.loc[item_id, 'artist_name']
        #             songs.append(f"{track_name} by {artist_name}")
        #     db_cluster_songs[cluster_id] = songs
        
        embeddings_list: List[Tensor] = []

        if self.use_v:
            v_values = torch.tensor(vads['v:float'].values, device=self._device)
            v_tokens = (v_values > 0.5).long()
            # print(sum(v_tokens == 0).item(), sum(v_tokens == 1).item())
            v_embeddings = self.token_embedding(v_tokens)
            embeddings_list.append(v_embeddings)

        if self.use_a:
            a_values = torch.tensor(vads['a:float'].values, device=self._device)
            a_tokens = (a_values > 0.5).long()
            # print(sum(a_tokens == 0).item(), sum(a_tokens == 1).item())
            a_embeddings = self.token_embedding(a_tokens + 2)
            embeddings_list.append(a_embeddings)

        if self.use_d:
            d_values = torch.tensor(vads['d:float'].values, device=self._device)
            d_tokens = (d_values > 0.5).long()
            # print(sum(d_tokens == 0).item(), sum(d_tokens == 1).item())
            d_embeddings = self.token_embedding(d_tokens + 4)
            embeddings_list.append(d_embeddings)

        if not embeddings_list:
            # Return an empty tensor with the correct batch dimension if no VAD factors are used
            return torch.empty(item_ids.size(0), 0, device=self._device)

        # Concatenate the selected embeddings
        return torch.cat(embeddings_list, dim=-1)
    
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
            history_e = self.item_embedding(user_history)
        else:
            history_e = self.item_embedding(user_history).clone().detach()
        
        #! Get VAD embeddings for the items in history (if any are active)
        history_vad_e = self.get_vad_embeddings(user_history.flatten()).view(
            history_e.size(0), self.item_window_size, -1
        )

        #! Concatenate item embeddings with VAD embeddings
        history_e = torch.cat([history_e, history_vad_e], dim=-1)

        #! Get the CLS token embedding
        cls_token_embedding = self.item_embedding(torch.tensor([self.item_embedding.num_embeddings - 1], device=self._device))
        
        #! Get the CLS VAD token embedding
        cls_vad_token_embedding = self.token_embedding(torch.tensor([6], device=self._device))
        
        #! Concatenate full CLS token embedding with N CLS VAD token embeddings, where N is the number of active VAD factors
        cls_vad_repeated = cls_vad_token_embedding.repeat(1, self.num_vad_factors)
        cls_token_embedding = torch.cat([cls_token_embedding, cls_vad_repeated], dim=-1)
        
        #! Extend CLS token to batch size
        cls_token_embedding = cls_token_embedding.expand(history_e.size(0), 1, -1)
        
        #! Prepend CLS token to history embeddings
        history_e = torch.cat([cls_token_embedding, history_e], dim=1)
        
        #! Limit the sequence length to item_window_size
        history_e = history_e[:, :self.item_window_size, :]
        
        #! Compute CLS token representation
        user_e = self.encoder_layer(history_e)[:, 0, :]
        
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
        
        # Get VAD embeddings for the item (if any are active)
        item_vad_e = self.get_vad_embeddings(item)

        # Concatenate item embedding with VAD embeddings
        item_e = torch.cat([item_e, item_vad_e], dim=-1)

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
        """
        raise NotImplementedError("Full prediction is not implemented yet.")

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
        """
        # Retrieve embeddings
        user_embeddings = self.compute_user_representation_as_cls(
            user_indices
        )
        candidate_item_embeddings = self.item_embedding(
            item_indices.clamp(min=0)
        )
        
        # Get VAD embeddings for the candidate items (if any are active)
        candidate_item_vad_embeddings = self.get_vad_embeddings(item_indices.clamp(min=0).flatten()).view(
            candidate_item_embeddings.size(0), candidate_item_embeddings.size(1), -1
        )

        # Concatenate item embeddings with VAD embeddings
        candidate_item_embeddings = torch.cat([candidate_item_embeddings, candidate_item_vad_embeddings], dim=-1)

        # Compute predictions efficiently
        predictions = torch.einsum(
            "bi,bji->bj", user_embeddings, candidate_item_embeddings
        )

        # Mask padded indices
        predictions[item_indices == -1] = -torch.inf
        return predictions.to(self._device)