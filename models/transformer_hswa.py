"""
Transformer with HSWA (Hierarchical Sliding Window Attention) for MSBATN.

Key changes from standard transformer:
1. NO positional encoding (paper specification)
2. Uses HSWA instead of standard attention
3. Designed for temporal sequences
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.hswa_attention import HSWAAttention


class HSWATransformerEncoder(nn.Module):
    """
    Transformer encoder using HSWA instead of standard attention.
    
    Paper: "MSBATN does not need explicit positional encodings, as its design 
    naturally captures sequence order and relationships through temporal 
    convolutions and attention mechanisms."
    """
    
    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        
        # Stack of transformer blocks with HSWA
        self.layers = nn.ModuleList([
            HSWATransformerBlock(
                d_model=d_model,
                nhead=nhead,
                layer_idx=i,
                total_layers=num_layers,
                dim_feedforward=dim_feedforward,
                dropout=dropout
            )
            for i in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, x):
        """
        Args:
            x: (B, T, d_model) input sequence
        
        Returns:
            output: (B, T, d_model)
        """
        # NO positional encoding added here (paper specification)
        
        # Pass through transformer blocks
        for layer in self.layers:
            x = layer(x)
        
        return self.norm(x)


class HSWATransformerBlock(nn.Module):
    """
    Single transformer block with HSWA attention + FFN.
    """
    
    def __init__(
        self,
        d_model: int,
        nhead: int,
        layer_idx: int,
        total_layers: int,
        dim_feedforward: int = 1024,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # HSWA attention
        self.hswa = HSWAAttention(
            d_model=d_model,
            num_heads=nhead,
            layer_idx=layer_idx,
            total_layers=total_layers,
            dropout=dropout
        )
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
    
    def forward(self, x):
        """
        Args:
            x: (B, T, d_model)
        
        Returns:
            output: (B, T, d_model)
        """
        # HSWA attention (with residual already inside HSWA)
        # But HSWA returns after layer norm, so we don't need another residual
        attn_out = self.hswa(x)  # Already includes residual + norm
        
        # FFN with residual
        ffn_out = self.ffn(attn_out)
        output = self.norm2(attn_out + ffn_out)
        
        return output


# Backward compatibility: keep TemporalTransformer as alias
TemporalTransformer = HSWATransformerEncoder
