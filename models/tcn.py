"""
Temporal Convolutional Network (TCN) Module
Multi-scale temporal modeling with dilated convolutions
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class DilatedResidualLayer(nn.Module):
    """Single dilated residual convolutional layer"""

    def __init__(self, in_channels: int, out_channels: int, dilation: int, dropout: float = 0.5):
        super().__init__()
        self.conv_dilated = nn.Conv1d(
            in_channels, out_channels, 3,
            padding=dilation, dilation=dilation
        )
        self.conv_1x1 = nn.Conv1d(out_channels, out_channels, 1)
        self.dropout = nn.Dropout(dropout)

        # Match dimensions for residual connection
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, x):
        out = F.relu(self.conv_dilated(x))
        out = F.relu(self.conv_1x1(out))
        out = self.dropout(out)

        # Residual connection
        if self.residual is not None:
            x = self.residual(x)

        return x + out


class SingleStageModel(nn.Module):
    """Single TCN stage with multiple dilated layers"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_layers: int,
        num_f_maps: int,
        dropout: float = 0.5
    ):
        super().__init__()
        self.conv_in = nn.Conv1d(in_channels, num_f_maps, 1)

        # Build dilated residual layers with exponentially increasing dilation
        self.layers = nn.ModuleList([
            DilatedResidualLayer(
                num_f_maps, num_f_maps,
                dilation=2**i,
                dropout=dropout
            )
            for i in range(num_layers)
        ])

        self.conv_out = nn.Conv1d(num_f_maps, out_channels, 1)

    def forward(self, x):
        out = self.conv_in(x)
        for layer in self.layers:
            out = layer(out)
        out = self.conv_out(out)
        return out


class MultiStageTCN(nn.Module):
    """Multi-stage TCN for temporal action segmentation"""

    def __init__(
        self,
        num_stages: int,
        num_layers: int,
        num_f_maps: int,
        dim: int,
        num_classes: int,
        dropout: float = 0.5
    ):
        super().__init__()
        self.num_stages = num_stages

        # First stage: input features -> predictions
        self.stage1 = SingleStageModel(dim, num_classes, num_layers, num_f_maps, dropout)

        # Subsequent stages: refine predictions
        self.stages = nn.ModuleList([
            SingleStageModel(num_classes, num_classes, num_layers, num_f_maps, dropout)
            for _ in range(num_stages - 1)
        ])

    def forward(self, x):
        """
        Args:
            x: (B, dim, T) - batch of temporal features

        Returns:
            outputs: List of (B, num_classes, T) predictions from each stage
        """
        outputs = []

        # First stage
        out = self.stage1(x)
        outputs.append(out)

        # Refinement stages
        for stage in self.stages:
            out = stage(F.softmax(out, dim=1))
            outputs.append(out)

        return outputs


class BoundaryRegressionHead(nn.Module):
    """Boundary regression head for detecting action boundaries"""

    def __init__(self, in_channels: int, num_f_maps: int = 64):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, num_f_maps, 3, padding=1)
        self.conv2 = nn.Conv1d(num_f_maps, num_f_maps, 3, padding=1)
        self.conv_out = nn.Conv1d(num_f_maps, 1, 1)  # Single channel for boundary probability

    def forward(self, x):
        """
        Args:
            x: (B, C, T) - temporal features

        Returns:
            boundaries: (B, 1, T) - boundary probabilities
        """
        out = F.relu(self.conv1(x))
        out = F.relu(self.conv2(out))
        out = torch.sigmoid(self.conv_out(out))
        return out
