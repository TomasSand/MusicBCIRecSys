import torch
import torch.nn as nn

from recbole.config import Config
from recbole.data import Interaction
from recbole.data.dataset import Dataset
from recbole.utils import InputType
from recbole.model.abstract_recommender import GeneralRecommender, AutoEncoderMixin
from recbole.model.loss import BPRLoss
from recbole.model.init import xavier_normal_initialization

from .modules.multi_directional_ropes import MultiDirectionalRoPE
from .modules.decoder_block import DecoderBlock
from .modules.first_token_attention import FirstTokenAttention


class NeuContextPreDecoderAttn(GeneralRecommender, AutoEncoderMixin):

    input_type = InputType.PAIRWISE

    def __init__(self, config: Config, dataset: Dataset) -> 'NeuContextPreDecoderAttn':
        """
        Initialize the NeuContext model.

        Args:
            config (Config): Configuration for the model.
            dataset (Dataset): Dataset containing user and item information.
        
        Returns:
            NeuContext: An instance of the NeuContext model.
        """
        
        # Call the superclass constructor
        super(NeuContextPreDecoderAttn, self).__init__(config, dataset)

        # Get additional config
        self.embedding_size = config['neu_context']['embedding_size']
        self.rope_max_seq_len = config['neu_context']['rope']['max_seq_len']
        self.rope_base = config['neu_context']['rope']['base']
        self.N = config['neu_context']['item_window_size']
        self.decoder_multiple_of = config['neu_context']['decoder']['multiple_of']
        self.decoder_dropout = config['neu_context']['decoder']['dropout']
        self.decoder_num_heads = config['neu_context']['decoder']['num_heads']
        
        # Create the multi-directional RoPE layers
        self.rope_multi_dim_3 = MultiDirectionalRoPE(
            dim=self.embedding_size,
            num_directions=3,
            max_seq_len=self.rope_max_seq_len,
            base=self.rope_base
        )
        self.rope_multi_dim_4 = MultiDirectionalRoPE(
            dim=self.embedding_size,
            num_directions=4,
            max_seq_len=self.rope_max_seq_len,
            base=self.rope_base
        )
        
        # Build the model
        self.build_model()
        
        # Define the loss function
        #? Use BPR loss based on contrastive context
        self.loss = BPRLoss()
        
        # Parameters initialization
        self.apply(xavier_normal_initialization)
        
        # Build the history items
        self.build_histroy_items(dataset)
    
    
    def build_model(self) -> None:
        """
        Build the NeuContext model.
        """
        
        # Define the user and item embeddings layers
        self.item_embedding = nn.Embedding(self.n_items + 2, self.embedding_size)
        
        # Define the attention module
        self.first_token_attention = FirstTokenAttention(self.embedding_size, self.decoder_num_heads)
        
        # Define the decoder block
        self.decoder = DecoderBlock(self.embedding_size, self.N * self.embedding_size, self.decoder_multiple_of, self.decoder_dropout)
    
    
    def forward_user(self, user_history: torch.Tensor, user_context: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """
        Compute the contextualized user embeddings.

        Args:
            user (torch.Tensor): The user IDs.
            user_context (tuple[torch.Tensor, torch.Tensor, torch.Tensor]): The user context values (VAD).

        Returns:
            torch.Tensor: The contextualized user embeddings.
        """
        
        # Get the embeddings for the user history
        user_history_embeddings = self.item_embedding(user_history)
        
        # Apply the first token attention to the user history embeddings
        e_u_attn, _ = self.first_token_attention(user_history_embeddings)
        
        # Apply the decoder block to the attention output
        e_u = self.decoder(e_u_attn.squeeze())
        
        # Merge the user context tensors into a single tensor
        user_context_vad = torch.cat(user_context, dim=1)
        user_context_vad = user_context_vad[:, [0, 2, 4]]
        
        # Apply the multi-directional RoPE to the user embeddings
        return self.rope_multi_dim_3(e_u, positions=user_context_vad)
    
    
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

        # Merge the item context tensors into a single tensor
        item_context_vads = torch.cat(item_context, dim=1)
        item_context_vads = item_context_vads[:, [0, 2, 4, 6]]
        
        # Apply the multi-directional RoPE to the item embeddings
        return self.rope_multi_dim_4(e_i, positions=item_context_vads)
    
    
    def predict(self, interaction: Interaction) -> torch.Tensor:
        """
        Predict the scores for the given interactions.

        Args:
            interaction (Interaction): The interaction data containing user and item information.

        Returns:
            torch.Tensor: The predicted scores for the interactions.
        """
        
        # Get the user and item IDs from the interaction
        item = interaction[self.ITEM_ID]
        
        # Get the user and item contexts
        user_context = interaction['user_v'], interaction['user_a'], interaction['user_d']
        item_context = interaction['track_v'], interaction['track_a'], interaction['track_d'], interaction['track_stsc']
        
        # Get the contextualized user embeddings
        user_history = self.history_item_id[interaction.user_id][:,:self.N]
        user_history[user_history == 0] = self.n_items
        e_cu = self.forward_user(user_history, user_context)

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
        pos_item = interaction[self.ITEM_ID]
        neg_item = interaction[self.NEG_ITEM_ID]
        
        # Get positive and negative contexts
        user_context = interaction['user_v'], interaction['user_a'], interaction['user_d']
        pos_item_context = interaction['track_v'], interaction['track_a'], interaction['track_d'], interaction['track_stsc']
        neg_item_context = interaction['neg_track_v'], interaction['neg_track_a'], interaction['neg_track_d'], interaction['neg_track_stsc']
        
        # Get the contextualized user embeddings
        user_history = (self.history_item_id[interaction.user_id][self.history_item_id[interaction.user_id] != interaction.track_id.unsqueeze(1)]).reshape(interaction.user_id.shape[0],self.history_item_id.shape[1] - 1)[:,:self.N]
        user_history[user_history == 0] = self.n_items
        clss = torch.broadcast_to(torch.tensor(self.n_items + 1, device="cuda"), (interaction.user_id.shape[0], 1))
        user_history = torch.cat((clss, user_history), dim=1)
        e_cu = self.forward_user(user_history, user_context)
        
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
