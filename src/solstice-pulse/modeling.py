"""SolsticePulse model implementation."""

import torch
import torch.nn as nn

from .config import SolsticePulseConfig
from .architectures.decoder_block import DecoderBlock
from .architectures.rmsnorm import RMSNorm


class SolsticePulse(nn.Module):
    def __init__(self, config: SolsticePulseConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.layers = nn.ModuleList([DecoderBlock(config) for _ in range(config.num_hidden_layers)])
        self.final_norm = RMSNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, input_ids, attention_mask=None):
        batch_size, seq_len = input_ids.shape
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.dropout(self.token_embedding(input_ids) + self.position_embedding(position_ids))

        if attention_mask is None:
            mask = torch.triu(torch.ones(seq_len, seq_len, device=input_ids.device) * -1e9, diagonal=1)
            mask = mask.view(1, 1, seq_len, seq_len)
        else:
            mask = (1.0 - attention_mask) * -1e9
            mask = mask.view(batch_size, 1, 1, seq_len)

        for layer in self.layers:
            x = layer(x, mask)

        return self.lm_head(self.final_norm(x))
