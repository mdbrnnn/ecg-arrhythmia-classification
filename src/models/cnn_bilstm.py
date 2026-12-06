from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BeatEncoder(nn.Module):
    def __init__(self, channels, kernel_sizes, embedding_dim: int, dropout: float):
        super().__init__()
        if len(channels) != len(kernel_sizes):
            raise ValueError("cnn_channels and kernel_sizes must have equal lengths.")
        blocks = []
        in_channels = 1
        for out_channels, kernel_size in zip(channels, kernel_sizes):
            blocks.append(ConvBlock(in_channels, int(out_channels), int(kernel_size)))
            in_channels = int(out_channels)
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.projection = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_channels, embedding_dim), nn.ReLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.pool(self.features(x)))


class CNNBiLSTMAttention(nn.Module):
    """Encode each beat with a CNN, then model nine-beat rhythm context."""

    def __init__(
        self,
        num_classes: int,
        cnn_channels=(32, 64, 128),
        kernel_sizes=(7, 5, 3),
        embedding_dim: int = 128,
        lstm_hidden_size: int = 96,
        lstm_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.35,
        attention: bool = True,
    ):
        super().__init__()
        self.encoder = BeatEncoder(cnn_channels, kernel_sizes, embedding_dim, dropout)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        recurrent_dim = lstm_hidden_size * (2 if bidirectional else 1)
        self.use_attention = attention
        self.attention = nn.Sequential(
            nn.Linear(recurrent_dim, recurrent_dim // 2),
            nn.Tanh(),
            nn.Linear(recurrent_dim // 2, 1),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(recurrent_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, sequence, 1, samples]
        batch, sequence, channels, samples = x.shape
        embeddings = self.encoder(x.reshape(batch * sequence, channels, samples))
        embeddings = embeddings.reshape(batch, sequence, -1)
        recurrent, _ = self.lstm(embeddings)
        if self.use_attention:
            weights = torch.softmax(self.attention(recurrent), dim=1)
            context = torch.sum(weights * recurrent, dim=1)
        else:
            context = recurrent[:, sequence // 2, :]
        return self.classifier(context)
