"""
Transformer Module for Long-range Temporal Dependencies
"""
import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for temporal sequences"""

    def __init__(self, d_model: int, max_len: int = 10000):
        super().__init__()

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: (B, T, d_model)

        Returns:
            x with positional encoding added
        """
        return x + self.pe[:x.size(1), :]


class TransformerEncoderLayer(nn.Module):
    """Single transformer encoder layer with multi-head attention"""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

        # Feedforward network
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, src_mask=None):
        """
        Args:
            src: (B, T, d_model)
            src_mask: Optional attention mask

        Returns:
            output: (B, T, d_model)
        """
        # Multi-head self-attention
        src2 = self.self_attn(src, src, src, attn_mask=src_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        # Feedforward
        src2 = self.linear2(self.dropout(torch.relu(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)

        return src


class TemporalTransformer(nn.Module):
    """Transformer encoder for capturing long-range temporal dependencies"""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_len: int = 10000
    ):
        super().__init__()
        self.d_model = d_model

        self.pos_encoder = PositionalEncoding(d_model, max_len)

        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)

    def forward(self, src, mask=None):
        """
        Args:
            src: (B, T, d_model) - temporal features
            mask: Optional attention mask

        Returns:
            output: (B, T, d_model) - transformed features
        """
        # Add positional encoding
        src = self.pos_encoder(src)
        src = self.dropout(src)

        # Apply transformer layers
        output = src
        for layer in self.encoder_layers:
            output = layer(output, mask)

        return output


class BoundaryAwareAttention(nn.Module):
    """
    Boundary-aware attention mechanism that focuses on action boundaries
    """

    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads

        self.attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # Boundary weighting
        self.boundary_proj = nn.Linear(1, num_heads)

    def forward(self, x, boundary_probs=None):
        """
        Args:
            x: (B, T, d_model) - temporal features
            boundary_probs: (B, 1, T) - boundary probabilities from regression head

        Returns:
            output: (B, T, d_model) - boundary-aware features
        """
        # Standard self-attention
        attn_output, attn_weights = self.attention(x, x, x)

        # If boundary probabilities provided, weight attention by boundaries
        if boundary_probs is not None:
            # boundary_probs: (B, 1, T) -> (B, T, 1)
            boundary_probs = boundary_probs.transpose(1, 2)

            # Project to multi-head weights: (B, T, num_heads)
            boundary_weights = torch.sigmoid(self.boundary_proj(boundary_probs))

            # Apply boundary weighting (this is a simplified version)
            # In practice, you might want more sophisticated weighting
            attn_output = attn_output * (1 + boundary_weights.mean(dim=-1, keepdim=True))

        # Residual connection and normalization
        output = self.norm(x + self.dropout(attn_output))

        return output
