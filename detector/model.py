import torch
import torch.nn as nn


class WatermarkDetector(nn.Module):
    """CNN feature extractor with temporal GRU head for robust video bit prediction.

    Expects input shaped (T, C, H, W) or (N, T, C, H, W). Applies frame-wise
    CNN, then aggregates over time with a GRU before projecting to bit logits.
    """

    def __init__(self, num_bits: int = 64, temporal_hidden: int = 128, temporal_layers: int = 1):
        super().__init__()
        self.num_bits = num_bits
        self.feature = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.spatial_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 256), nn.ReLU(inplace=True),
        )
        self.temporal = nn.GRU(input_size=256, hidden_size=temporal_hidden, num_layers=temporal_layers, batch_first=True, bidirectional=False)
        self.dropout = nn.Dropout(p=0.3)
        self.out = nn.Linear(temporal_hidden, num_bits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept (T, C, H, W) or (N, T, C, H, W)
        if x.dim() == 4:
            x = x.unsqueeze(0)
        assert x.dim() == 5, "Expected input of shape (N, T, C, H, W)"
        N, T, C, H, W = x.shape
        x = x.view(N * T, C, H, W)
        x = self.feature(x)
        x = self.spatial_head(x)  # (N*T, 256)
        x = x.view(N, T, -1)
        y, _ = self.temporal(x)   # (N, T, hidden)
        y = self.dropout(y)
        y = y.mean(dim=1)         # temporal average pooling
        logits = self.out(y)      # (N, num_bits)
        return logits


