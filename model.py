"""
model.py - Bidirectional LSTM model for binary sentiment classification.
"""

import torch
import torch.nn as nn


class SentimentLSTM(nn.Module):
    """
    A bidirectional LSTM for sentiment analysis.

    Architecture
    ------------
    Embedding  ->  Bi-LSTM (2 layers)  ->  Dropout  ->  FC  ->  Sigmoid

    The final hidden states from both directions of the last LSTM layer are
    concatenated and passed through a fully-connected layer to produce a
    single probability (positive sentiment).
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=pad_idx,
        )
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        # bidirectional → hidden_dim * 2
        self.fc = nn.Linear(hidden_dim * 2, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : LongTensor of shape (batch, seq_len)

        Returns
        -------
        Tensor of shape (batch,) with values in [0, 1]
        """
        embedded = self.embedding(x)            # (batch, seq, embed_dim)
        _, (hidden, _) = self.lstm(embedded)     # hidden: (num_layers*2, batch, hidden_dim)

        # Concatenate the final forward and backward hidden states
        # hidden[-2] = last layer forward, hidden[-1] = last layer backward
        hidden_cat = torch.cat((hidden[-2], hidden[-1]), dim=1)  # (batch, hidden_dim*2)

        out = self.dropout(hidden_cat)
        out = self.fc(out)                       # (batch, 1)
        out = self.sigmoid(out).squeeze(1)       # (batch,)
        return out
