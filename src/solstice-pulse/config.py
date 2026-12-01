from dataclasses import dataclass


@dataclass
class SolsticePulseConfig:
    vocab_size: int = 50257
    max_position_embeddings: int = 2048
    hidden_size: int = 768
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    num_hidden_layers: int = 12
    dropout_rate: float = 0.1
