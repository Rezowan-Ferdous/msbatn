"""
MSBATN - Multi-Staged Boundary Aware Transformer Network
Combines TCN and Transformer for temporal action segmentation with boundary detection
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.tcn import MultiStageTCN, BoundaryRegressionHead
from models.transformer import TemporalTransformer, BoundaryAwareAttention


class MSBATN(nn.Module):
    """
    Multi-Staged Boundary Aware Transformer Network

    Architecture:
        Input Features -> Multi-Stage TCN -> Transformer -> Boundary-Aware Fusion -> Predictions
                                    |
                                    +-> Boundary Regression Head
    """

    def __init__(
        self,
        num_classes: int,
        num_stages: int = 4,
        num_layers: int = 10,
        num_f_maps: int = 64,
        input_dim: int = 2048,
        # Transformer parameters
        transformer_heads: int = 8,
        transformer_layers: int = 4,
        transformer_dim: int = 256,
        transformer_feedforward: int = 1024,
        # Other parameters
        dropout: float = 0.5,
        use_boundary_loss: bool = True
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_stages = num_stages
        self.use_boundary_loss = use_boundary_loss

        # Multi-stage TCN for temporal modeling
        self.tcn = MultiStageTCN(
            num_stages=num_stages,
            num_layers=num_layers,
            num_f_maps=num_f_maps,
            dim=input_dim,
            num_classes=num_classes,
            dropout=dropout
        )

        # Boundary regression head (operates on TCN features)
        if use_boundary_loss:
            self.boundary_head = BoundaryRegressionHead(
                in_channels=num_f_maps,
                num_f_maps=64
            )

            # Feature adapter for boundary head
            self.boundary_feature_adapter = nn.Conv1d(input_dim, num_f_maps, 1)

        # Projection layer to transformer dimension
        self.to_transformer = nn.Conv1d(num_classes, transformer_dim, 1)

        # Transformer for long-range dependencies
        self.transformer = TemporalTransformer(
            d_model=transformer_dim,
            nhead=transformer_heads,
            num_layers=transformer_layers,
            dim_feedforward=transformer_feedforward,
            dropout=dropout
        )

        # Boundary-aware attention
        self.boundary_attention = BoundaryAwareAttention(
            d_model=transformer_dim,
            num_heads=transformer_heads,
            dropout=dropout
        )

        # Final prediction head
        self.final_proj = nn.Sequential(
            nn.Conv1d(transformer_dim, num_f_maps, 1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(num_f_maps, num_classes, 1)
        )

    def forward(self, x, return_boundary=False):
        """
        Args:
            x: (B, input_dim, T) - input temporal features
            return_boundary: bool - whether to return boundary predictions

        Returns:
            If return_boundary:
                dict with keys:
                    - 'predictions': List of (B, num_classes, T) from each stage + final
                    - 'boundaries': (B, 1, T) boundary probabilities
            Else:
                List of (B, num_classes, T) predictions from each stage
        """
        batch_size, _, seq_len = x.shape

        # Stage 1: Multi-stage TCN
        tcn_outputs = self.tcn(x)  # List of (B, num_classes, T)

        # Boundary detection (on original features)
        boundary_probs = None
        if self.use_boundary_loss:
            boundary_features = self.boundary_feature_adapter(x)
            boundary_probs = self.boundary_head(boundary_features)  # (B, 1, T)

        # Stage 2: Transformer refinement on final TCN output
        tcn_final = tcn_outputs[-1]  # (B, num_classes, T)

        # Project to transformer dimension
        transformer_input = self.to_transformer(tcn_final)  # (B, transformer_dim, T)

        # Convert to (B, T, transformer_dim) for transformer
        transformer_input = transformer_input.transpose(1, 2)

        # Apply transformer
        transformer_output = self.transformer(transformer_input)  # (B, T, transformer_dim)

        # Stage 3: Boundary-aware attention
        if boundary_probs is not None:
            transformer_output = self.boundary_attention(
                transformer_output,
                boundary_probs
            )

        # Convert back to (B, transformer_dim, T)
        transformer_output = transformer_output.transpose(1, 2)

        # Final prediction
        final_output = self.final_proj(transformer_output)  # (B, num_classes, T)

        # Combine all outputs
        all_outputs = tcn_outputs + [final_output]

        if return_boundary and boundary_probs is not None:
            return {
                'predictions': all_outputs,
                'boundaries': boundary_probs
            }
        else:
            return all_outputs

    def predict(self, x):
        """
        Inference mode - returns only final prediction

        Args:
            x: (B, input_dim, T)

        Returns:
            prediction: (B, num_classes, T)
            boundaries: (B, 1, T) if use_boundary_loss else None
        """
        with torch.no_grad():
            if self.use_boundary_loss:
                output = self.forward(x, return_boundary=True)
                return output['predictions'][-1], output['boundaries']
            else:
                outputs = self.forward(x)
                return outputs[-1], None


def build_msbatn(config):
    """
    Build MSBATN model from configuration

    Args:
        config: dict with model parameters

    Returns:
        MSBATN model
    """
    return MSBATN(
        num_classes=config.get('num_classes', 10),
        num_stages=config.get('num_stages', 4),
        num_layers=config.get('num_layers', 10),
        num_f_maps=config.get('num_f_maps', 64),
        input_dim=config.get('input_dim', 2048),
        transformer_heads=config.get('transformer_heads', 8),
        transformer_layers=config.get('transformer_layers', 4),
        transformer_dim=config.get('transformer_dim', 256),
        transformer_feedforward=config.get('transformer_feedforward', 1024),
        dropout=config.get('dropout', 0.5),
        use_boundary_loss=config.get('use_boundary_loss', True)
    )
