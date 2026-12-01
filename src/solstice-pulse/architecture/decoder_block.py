import torch.nn as nn

from .attention import Attention
from .mlp import MLP
from .rmsnorm import RMSNorm


class DecoderBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = Attention(config)
        self.attn_norm = RMSNorm(config.hidden_size)
        self.mlp = MLP(config.hidden_size, config.intermediate_size, config.dropout_rate)
        self.mlp_norm = RMSNorm(config.hidden_size)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, x, attention_mask=None):
        residual = x
        x = residual + self.dropout(self.attention(self.attn_norm(x), attention_mask))
        residual = x
        return residual + self.dropout(self.mlp(self.mlp_norm(x)))
