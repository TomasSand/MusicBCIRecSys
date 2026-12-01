from torch import nn
from torch.nn import functional as F


class SwiGLUFeedForward(nn.Module):
    
    def __init__(self, dim, hidden_dim, multiple_of, dropout=0.0):
        super().__init__()
        hidden = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        x = self.w2(F.silu(self.w1(x)) * self.w3(x))
        return self.dropout(x)
