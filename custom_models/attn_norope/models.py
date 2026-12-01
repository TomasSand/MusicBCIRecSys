# pylint: disable = R0801, E1102, W0221, C0103, W0613, W0235
from typing import Any, List

import torch
from pandas import DataFrame
from torch import nn, Tensor
from torch.nn import Module
from scipy.sparse import csr_matrix, coo_matrix
from torch.nn.init import xavier_normal_
from torch.nn.utils.rnn import pad_sequence

from warprec.recommenders.base_recommender import IterativeRecommender
from warprec.recommenders.losses import BPRLoss
from warprec.data.dataset import Interactions, Sessions
from warprec.utils.registry import model_registry

from custom_models.linear.modules.multi_directional_ropes import MultiDirectionalRoPE


@model_registry.register(name="NeuContextAttnNoRope")
class NeuContextAttnNoRope(IterativeRecommender):
    """Implementation of NeuContextAttnNoRope adapted for WarpRec framework.
    
    This model uses multi-directional Rotational Positional Embeddings (RoPE)
    to incorporate contextual information (VAD and VADS) into user and item
    embeddings for recommendation.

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
        item_window_size (int): The size of the item context window (N).
        batch_size (int): The batch size used for training.
        weight_decay (float): The value of weight decay used in the optimizer.
        epochs (int): The number of training epochs.
        learning_rate (float): The learning rate value.
    """
    
    embedding_size: int
    rope_max_seq_len: int
    rope_base: float
    rope_interleaved: bool
    item_window_size: int
    nhead: int
    dim_feedforward: int
    dropout: float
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
        self._name = "NeuContextAttnNoRope"
        
        self.item_mapping: dict = info.get("item_mapping", None)
        self.n_users: int = info.get("users", None)
        self.n_items: int = info.get("items", None)
        if not self.n_users or not self.n_items:
            raise ValueError(
                "Both 'users' and 'items' must be provided to initialize the model."
            )
        
        self.embedding_size *= self.nhead
        # Initialize item and user embeddings
        self.item_embedding = nn.Embedding(self.n_items + 2, self.embedding_size) #? Padding + CLS
        
        # Define linear neural projection layer
        self.neural_projection = nn.Linear(self.item_window_size * self.embedding_size, self.embedding_size)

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
        
        # Store interactions as sparse matrix
        # self.interactions = get_padded_tensor_from_coo(interactions.get_sparse(), self.item_window_size, self.n_items)
        self.interactions = interactions._to_history()[0][:, :self.item_window_size]

        # Preload context data into tensors for faster access
        # self._prepare_context_lookups()
        
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embedding_size,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            batch_first=True  # Molto comune per convenienza
        )
        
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
    
    def _prepare_context_lookups(self) -> None:
        """Prepare optimized tensors for fast access to contextual data.
        
        This function converts pandas dataframes into pre-allocated tensors for more efficient
        access during training and prediction phases. This significantly improves computational
        performance by avoiding repeated dataframe lookups.
        """
        # Convert dataframes to tensors for fast access
        self.user_vad_tensor = torch.tensor(self.user_vad[['v:float', 'a:float', 'd:float']].values, dtype=torch.float, device=self._device)
        self.items_vads_tensor = torch.tensor(self.items_vads[['v:float', 'a:float', 'd:float', 'stsc:float']].values, dtype=torch.float, device=self._device)

    def _get_batch_user_context(self, user_ids: Tensor) -> Tensor:
        """Retrieve context vectors for a batch of users using tensor indexing.
        
        Args:
            user_ids (Tensor): Tensor of user IDs.
            
        Returns:
            Tensor: Tensor of context vectors for the specified users.
        """
        return self.user_vad_tensor[user_ids]
    
    def _get_batch_item_context(self, item_ids: Tensor) -> Tensor:
        """Retrieve context vectors for a batch of items using tensor indexing.
        
        Args:
            item_ids (Tensor): Tensor of item IDs.
            
        Returns:
            Tensor: Tensor of context vectors for the specified items.
        """
        return self.items_vads_tensor[item_ids.clamp(min=0)]
    
    def _get_contextualized_user_embedding(self, user_history: Tensor, user_contexts: Tensor) -> Tensor:
        """Compute the contextualized user embeddings.
        
        This method applies multi-directional Rotational Positional Embeddings (RoPE)
        to incorporate VAD emotional context into user embeddings.
        
        Args:
            user_history (Tensor): Tensor of user history item IDs.
            user_contexts (Tensor): Tensor of VAD context values.

        Returns:
            Tensor: Contextualized user embeddings.
        """
        # Get the embeddings for the user history
        user_history_embeddings = self.item_embedding(user_history) # Output: batch_size, seq_len, embedding_size

        # Prepend CLS token embedding (learnable) from item embeddings at index n_items + 1
        cls_token_embedding = self.item_embedding(torch.tensor([self.n_items + 1], device=self._device)).unsqueeze(0).expand(user_history_embeddings.size(0), -1, -1)
        user_history_embeddings = torch.cat((cls_token_embedding, user_history_embeddings), dim =1)[:, :self.item_window_size, :]
        # user_history_embeddings = torch.transpose(user_history_embeddings, 1, 2)
        
        # Project the user history embeddings to the desired size
        # e_u = self.neural_projection(user_history_embeddings.flatten(start_dim=1))
        
        
        
        e_u = self.encoder_layer(user_history_embeddings) # Input: batch_size, seq_len, embedding_size
        
        # e_u = self.neural_projection(e_u.flatten(start_dim=1))
        e_u = e_u[:, 0, :] # Take only the CLS token output
        
        return e_u
        # Apply RoPE to incorporate user context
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
        # Get base item embeddings and apply rotational positional encoding
        e_i = self.item_embedding(item_ids.clamp(min=0).to(self._device))
        return e_i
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
        
        # Compute contextualized embeddings
        e_cu, e_ci, e_cin = self.forward(user, pos_item, neg_item)
        
        # Compute scores and loss
        pos_scores = torch.mul(e_cu, e_ci).sum(dim=1)
        neg_scores = torch.mul(e_cu, e_cin).sum(dim=1)
        loss: Tensor = self.loss(pos_scores, neg_scores)
        
        return loss
    
    def forward(
        self,
        user_ids: Tensor,
        pos_item: Tensor,
        neg_item: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Forward pass for computing recommendation scores.
        
        Args:
            user_ids (Tensor): Tensor of user IDs.
            item_ids (Tensor): Tensor of item IDs.
            user_contexts (Tensor): Tensor of VAD context values for users.
            item_contexts (Tensor): Tensor of VADS context values for items.
            
        Returns:
            tuple[Tensor, Tensor, Tensor]: Contextualized embeddings for users, positive items, and negative items.
        """
        # Get user history
        user_history = self.interactions[user_ids.tolist()].to(self._device)
        
        # Retrieve contexts for users and items using pre-loaded tensor lookups
        # user_context = self._get_batch_user_context(user_ids)
        user_context = None
        # pos_item_context = self._get_batch_item_context(pos_item)
        if neg_item is not None:
        #     neg_item_context = self._get_batch_item_context(neg_item)
            neg_item_context = None
        pos_item_context = None
        
        # Get contextualized embeddings
        e_cu = self._get_contextualized_user_embedding(user_history, user_context)
        e_ci = self._get_contextualized_item_embedding(pos_item, pos_item_context)
        if neg_item is not None:
            e_cin = self._get_contextualized_item_embedding(neg_item, neg_item_context)
        else:
            e_cin = None
        
        # Free memory
        del user_history
        
        return e_cu, e_ci, e_cin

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
        raise NotImplementedError("This method is not implemented yet.")
        # Retrieve user contexts using vectorized indexing
        all_user_contexts = self._get_batch_user_context(user_indices)
        
        # Get user history
        user_history = self.interactions[user_indices.tolist()].to(self._device)
        
        # Get contextualized user embeddings
        all_user_emb = self._get_contextualized_user_embedding(user_history, all_user_contexts)
        
        # Get all items indices and contexts
        all_item_indices = torch.arange(self.n_items, device=self._device)
        all_item_contexts = self._get_batch_item_context(all_item_indices)
        
        # Get contextualized item embeddings
        all_item_emb_expanded = self._get_contextualized_item_embedding(all_item_indices, all_item_contexts)
        
        # Calculate scores using matrix multiplication
        predictions = torch.matmul(all_user_emb, all_item_emb_expanded.t())
        
        # Free memory
        del user_history
        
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
    
    # @torch.no_grad()
    # def predict_sampled(
    #     self,
    #     train_batch: Tensor,
    #     user_indices: Tensor,
    #     item_indices: Tensor,
    #     *args: Any,
    #     **kwargs: Any,
    # ) -> Tensor:
    #     """Generate predictions for a batch of users against specific candidate items.

    #     This method computes predictions for a batch of users against a batch of
    #     candidate items, considering their contextual embeddings. Unlike predict_full,
    #     this method calculates embeddings for a specific subset of items on the fly.

    #     Args:
    #         train_batch (Tensor): The train batch of user interactions.
    #         user_indices (Tensor): The batch of user indices.
    #         item_indices (Tensor): The batch of item indices.
    #         *args (Any): List of arguments.
    #         **kwargs (Any): The dictionary of keyword arguments.

    #     Returns:
    #         Tensor: The score matrix {user x pad_seq}.
    #     """
        
    #     # Retrieve user contexts using vectorized indexing
    #     # all_user_contexts = self._get_batch_user_context(user_indices)
    #     all_user_contexts = None
        
    #     # Get user history
    #     user_history = self.interactions[user_indices.tolist()].to(self._device)
        
    #     # Get contextualized user embeddings
    #     all_user_emb = self._get_contextualized_user_embedding(user_history, all_user_contexts)
        
    #     # Handle item indices and contexts
    #     valid_item_indices = item_indices.clamp(min=0)
        
    #     # Get tensor shapes
    #     batch_size, seq_length = valid_item_indices.shape
        
    #     # Flatten tensors for embedding and context retrieval
    #     valid_item_indices_flat = valid_item_indices.view(-1)
    #     # item_contexts = self._get_batch_item_context(valid_item_indices_flat)
    #     item_contexts = None
        
    #     # Get flattened contextualized item embeddings
    #     all_item_emb_flat = self._get_contextualized_item_embedding(valid_item_indices_flat, item_contexts)
        
    #     # Reshape embeddings back to original form
    #     embedding_dim = all_item_emb_flat.shape[-1]
    #     all_item_emb_expanded = all_item_emb_flat.view(batch_size, seq_length, embedding_dim)
        
    #     # Unsqueeze user embeddings for batch matrix multiplication
    #     all_user_emb_expanded = all_user_emb.unsqueeze(1)
        
    #     # Calculate scores using batch matrix multiplication
    #     predictions = torch.bmm(all_user_emb_expanded, all_item_emb_expanded.transpose(1, 2)).squeeze(1)
        
    #     # Free memory
    #     del user_history
        
    #     # Mask padded indices
    #     predictions[item_indices == -1] = -torch.inf
    #     return predictions


def get_padded_tensor_pytorch(sparse_matrix: csr_matrix, n: int, padding_idx: int) -> Tensor:
    """
    Convert a sparse matrix to a padded and truncated PyTorch tensor.

    Args:
        sparse_matrix: The input sparse matrix in CSR format.
        n: The desired number of columns in the output tensor.

    Returns:
        A PyTorch tensor of shape (num_rows, n).
    """
    
    # For each row in the sparse matrix, get the column indices
    sequences = []
    for i in range(sparse_matrix.shape[0]):
        
        # Get the column indices for the current row
        row_start = sparse_matrix.indptr[i]
        row_end = sparse_matrix.indptr[i + 1]
        col_indices = sparse_matrix.indices[row_start:row_end]
        
        # Create a tensor from the column indices
        seq_tensor = torch.tensor(col_indices, dtype=torch.long).clamp(min=0)
        
        # Push to the list of sequences
        sequences.append(seq_tensor)
    
    # Pad and truncate the sequences to ensure uniform length
    padded_tensor = pad_sequence(sequences, batch_first=True, padding_value=padding_idx)[:, :n]
    
    return padded_tensor

def get_padded_tensor_from_coo(sparse_matrix: coo_matrix, n: int, padding_idx: int) -> Tensor:
    """
    Converte una matrice sparsa in formato COO in un tensore PyTorch 
    troncato e riempito (padded).

    Args:
        sparse_matrix: La matrice sparsa di input in formato COO.
        n: Il numero desiderato di colonne nel tensore di output.
        padding_idx: Il valore da utilizzare per il riempimento (padding).

    Returns:
        Un tensore PyTorch di forma (num_rows, n).
    """
    
    # Crea una lista di liste per raggruppare gli indici di colonna per ogni riga.
    # La dimensione è data dal numero di righe della matrice sparsa.
    num_rows = sparse_matrix.shape[0]
    sequences_by_row = [[] for _ in range(num_rows)]
    
    # Itera sulle coordinate (riga, colonna) degli elementi non-zero
    # e popola la lista.
    for row_idx, col_idx in zip(sparse_matrix.row, sparse_matrix.col):
        sequences_by_row[row_idx].append(col_idx)
        
    # Converte ogni lista di indici di colonna in un tensore PyTorch.
    sequences = []
    for row_indices in sequences_by_row:
        # Tronca la sequenza se è più lunga di n
        truncated_indices = row_indices[:n]
        seq_tensor = torch.tensor(truncated_indices, dtype=torch.long)
        sequences.append(seq_tensor)
    
    # Riempie (pad) le sequenze per garantire che abbiano tutte la stessa lunghezza.
    # La lunghezza sarà quella della sequenza più lunga (ma non superiore a n).
    # batch_first=True assicura che l'output abbia forma (batch_size, sequence_length).
    padded_tensor = pad_sequence(sequences, batch_first=True, padding_value=padding_idx)
    
    # Gestisce il caso in cui la sequenza più lunga sia comunque più corta di n.
    # In questo caso, è necessario aggiungere ulteriore padding alla fine.
    current_n = padded_tensor.shape[1]
    if current_n < n:
        padding_to_add = torch.full(
            (num_rows, n - current_n), 
            padding_idx, 
            dtype=torch.long
        )
        padded_tensor = torch.cat([padded_tensor, padding_to_add], dim=1)
        
    return padded_tensor