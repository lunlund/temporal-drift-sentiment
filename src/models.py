"""Embedding -> one recurrent layer (RNN / LSTM / GRU) -> linear (3 logits)."""

import torch.nn as nn


class RecurrentClassifier(nn.Module):
    def __init__(self, vocab_size, model_type="lstm"):
        super().__init__()
        # TODO

    def forward(self, x):
        # x: [batch, 256] token ids -> [batch, 3] logits
        # TODO
        pass
