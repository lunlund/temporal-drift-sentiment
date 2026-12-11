
"""Embedding -> one recurrent layer (RNN / LSTM / GRU) -> linear (3 logits)."""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from src import config


class RecurrentClassifier(nn.Module):
    def __init__(self, vocab_size, model_type="lstm", pretrained_weights=None):
        super().__init__()

        model_type = model_type.lower()

        if model_type not in config.MODEL_TYPES:
            raise ValueError(
                f"Unsupported model type: {model_type}. "
                f"Choose from {config.MODEL_TYPES}."
            )

        self.model_type = model_type

        # Word embedding layer: pretrained (e.g. GloVe) if weights are given, else random
        if pretrained_weights is not None:
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_weights,
                freeze=config.FREEZE_EMBEDDING,
                padding_idx=0
            )
        else:
            self.embedding = nn.Embedding(
                num_embeddings=vocab_size,
                embedding_dim=config.EMBED_DIM,
                padding_idx=0
            )

        # Select recurrent layer
        if model_type == "rnn":
            self.rnn = nn.RNN(
                input_size=config.EMBED_DIM,
                hidden_size=config.HIDDEN_DIM,
                num_layers=1,
                batch_first=True
            )

        elif model_type == "lstm":
            self.rnn = nn.LSTM(
                input_size=config.EMBED_DIM,
                hidden_size=config.HIDDEN_DIM,
                num_layers=1,
                batch_first=True
            )

        else:  # GRU
            self.rnn = nn.GRU(
                input_size=config.EMBED_DIM,
                hidden_size=config.HIDDEN_DIM,
                num_layers=1,
                batch_first=True
            )

        # Dropout and classification layer
        self.dropout = nn.Dropout(config.DROPOUT)

        self.fc = nn.Linear(
            config.HIDDEN_DIM,
            config.NUM_CLASSES
        )

    def forward(self, x, lengths):
        """
        Args:
            x: Token IDs, shape [batch_size, sequence_length]
            lengths: Actual sequence lengths, shape [batch_size]

        Returns:
            logits: Shape [batch_size, num_classes]
        """

        # [batch_size, sequence_length]
        # -> [batch_size, sequence_length, embedding_dim]
        embedded = self.embedding(x)

        # Ignore padding tokens during recurrent computation
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        # Recurrent layer
        _, hidden = self.rnn(packed)

        # LSTM returns (hidden_state, cell_state)
        if self.model_type == "lstm":
            hidden = hidden[0]

        # Last layer's final hidden state
        # [1, batch_size, hidden_dim]
        # -> [batch_size, hidden_dim]
        final_hidden = hidden[-1]

        # Classification
        output = self.dropout(final_hidden)
        logits = self.fc(output)

        return logits
