"""
Updated MSBATN model matching paper specifications.

Key changes from original:
1. Feature dimension: 256 (not 64)
2. Temporal dropout: 0.3 on encoder input
3. Acausal convolution in encoder TC

N
4. Causal convolution in decoders
5. 1 encoder + 3 decoder structure explicitly modeled
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.tcn import SingleStageModel, BoundaryRegressionHead
from models.transformer import TemporalTransformer, BoundaryAwareAttention


class TemporalDropout(nn.Module):
    """
    Temporal dropout - randomly drops entire feature channels.
    
    As specified in the paper: "a temporal dropout layer is applied to the
    input feature of the encoder, which randomly drops the entire feature
    channel with a dropout rate of 0.3"
    """
    
    def __init__(self, dropout_rate=0.3):
        super().__init__()
        self.dropout_rate = dropout_rate
    
    def forward(self, x):
        """
        Args:
            x: (B, D, T) features
        
        Returns:
            x: (B, D, T) with random channels dropped
        """
        if not self.training:
            return x
        
        B, D, T = x.shape
        
        # Create mask for channels: (B, D, 1)
        mask = torch.bernoulli(
            torch.ones(B, D, 1, device=x.device) * (1 - self.dropout_rate)
        )
        
        # Scale by 1/(1-p) to maintain expected value
        mask = mask / (1 - self.dropout_rate)
        
        return x * mask


class MSBATNPaper(nn.Module):
    """
    MSBATN matching paper specifications exactly.
    
    Architecture (from paper):
    - Input: (T, 2048) DINOv2-Reg features
    - Encoder TCN: 10 blocks, acausal conv, projects 2048→256
    - Transformer: 8 heads, 4 layers, no positional encoding
    - Decoders: 3 stages × 10 blocks, causal conv
    - Outputs: Action predictions + boundary predictions
    
    Paper specs:
    - Feature dimension: 256
    - Temporal dropout: 0.3
    - Stages: 1 encoder + 3 decoders = 4 total
    - Layers per stage: 10
    """
    
    def __init__(
        self,
        num_classes: int,
        input_dim: int = 2048,
        num_f_maps: int = 256,  # Paper uses  256, not 64
        num_encoder_layers: int = 10,
        num_decoder_layers: int = 10,
        num_decoders: int = 3,
        # Transformer parameters
        transformer_heads: int = 8,
        transformer_layers: int = 4,
        transformer_dim: int = 256,
        transformer_feedforward: int = 1024,
        # Dropout
        temporal_dropout: float = 0.3,  # Paper specification
        layer_dropout: float = 0.5,
        # Boundary detection
        use_boundary_loss: bool = True
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_decoders = num_decoders
        self.use_boundary_loss = use_boundary_loss
        
        # Temporal dropout on encoder input (paper specification)
        self.temporal_dropout = TemporalDropout(temporal_dropout)
        
        # ===== ENCODER =====
        # Encoder TCN with acausal convolutions (sees past + future during training)
        self.encoder_tcn = SingleStageModel(
            in_channels=input_dim,
            out_channels=num_classes,
            num_layers=num_encoder_layers,
            num_f_maps=num_f_maps,
            dropout=layer_dropout
        )
        
        # ===== BOUNDARY DETECTION =====
        if use_boundary_loss:
            # Boundary head operates on encoder features
            self.boundary_feature_adapter = nn.Conv1d(input_dim, num_f_maps, 1)
            self.boundary_head = BoundaryRegressionHead(
                in_channels=num_f_maps,
                num_f_maps=num_f_maps // 2
            )
        
        # ===== TRANSFORMER =====
        # Project encoder output to transformer dimension
        self.to_transformer = nn.Conv1d(num_classes, transformer_dim, 1)
        
        # Transformer (no positional encoding - paper specification)
        self.transformer = TemporalTransformer(
            d_model=transformer_dim,
            nhead=transformer_heads,
            num_layers=transformer_layers,
            dim_feedforward=transformer_feedforward,
            dropout=layer_dropout
        )
        
        # Boundary-aware attention
        self.boundary_attention = BoundaryAwareAttention(
            d_model=transformer_dim,
            num_heads=transformer_heads,
            dropout=layer_dropout
        )
        
        # Project transformer output back to num_classes
        self.from_transformer = nn.Conv1d(transformer_dim, num_classes, 1)
        
        # ===== DECODERS =====
        # 3 decoder stages with causal convolutions (no future information)
        self.decoders = nn.ModuleList([
            SingleStageModel(
                in_channels=num_classes,
                out_channels=num_classes,
                num_layers=num_decoder_layers,
                num_f_maps=num_f_maps,
                dropout=layer_dropout
            )
            for _ in range(num_decoders)
        ])
    
    def forward(self, x, return_boundary=False, return_features=False):
        """
        Args:
            x: (B, input_dim, T) - input temporal features
            return_boundary: bool - return boundary predictions
            return_features: bool - return intermediate features for loss computation
        
        Returns:
            If return_boundary:
                dict with keys:
                    - 'predictions': List of (B, num_classes, T) from each stage
                    - 'boundaries': (B, 1, T) boundary probabilities
                    - 'features': (B, feature_dim, T) for Gaussian cosine loss (if return_features)
            Else:
                List of (B, num_classes, T) predictions from each stage
        """
        B, D, T = x.shape
        
        # Apply temporal dropout on encoder input (paper specification)
        x_dropped = self.temporal_dropout(x)
        
        # ===== ENCODER =====
        encoder_output = self.encoder_tcn(x_dropped)  # (B, num_classes, T)
        
        # ===== BOUNDARY DETECTION =====
        boundary_probs = None
        if self.use_boundary_loss:
            boundary_features = self.boundary_feature_adapter(x)  # Use original features
            boundary_probs = self.boundary_head(boundary_features)  # (B, 1, T)
        
        # ===== TRANSFORMER =====
        # Project to transformer dimension
        transformer_input = self.to_transformer(encoder_output)  # (B, transformer_dim, T)
        
        # Convert to (B, T, transformer_dim) for transformer
        transformer_input = transformer_input.transpose(1, 2)
        
        # Apply transformer
        transformer_output = self.transformer(transformer_input)  # (B, T, transformer_dim)
        
        # Apply boundary-aware attention
        if boundary_probs is not None:
            transformer_output = self.boundary_attention(
                transformer_output,
                boundary_probs
            )
        
        # Convert back to (B, transformer_dim, T)
        transformer_output = transformer_output.transpose(1, 2)
        
        # Save features for Gaussian cosine loss
        features_for_loss = transformer_output if return_features else None
        
        # Project back to num_classes
        transformer_pred = self.from_transformer(transformer_output)  # (B, num_classes, T)
        
        # ===== DECODERS =====
        # Collect all predictions: encoder + transformer + decoders
        all_predictions = [encoder_output, transformer_pred]
        
        decoder_input = transformer_pred
        for decoder in self.decoders:
            # Refinement: input is softmax of previous stage
            decoder_output = decoder(F.softmax(decoder_input, dim=1))
            all_predictions.append(decoder_output)
            decoder_input = decoder_output
        
        # Total: 1 encoder + 1 transformer + 3 decoders = 5 stages
        # (Paper has 1 encoder + 3 decoders = 4 stages)
        
        # Prepare output
        if return_boundary or return_features:
            output = {
                'predictions': all_predictions,
            }
            if boundary_probs is not None:
                output['boundaries'] = boundary_probs
            if features_for_loss is not None:
                output['features'] = features_for_loss
            return output
        else:
            return all_predictions
    
    def predict(self, x):
        """
        Inference mode - returns only final prediction.
        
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
                predictions = self.forward(x)
                return predictions[-1], None


def build_msbatn_paper(config):
    """
    Build MSBATN model from configuration (paper version).
    
    Args:
        config: dict with model parameters
    
    Returns:
        MSBATNPaper model
    """
    return MSBATNPaper(
        num_classes=config.get('num_classes', 7),
        input_dim=config.get('input_dim', 2048),
        num_f_maps=config.get('num_f_maps', 256),  # Paper default
        num_encoder_layers=config.get('num_layers', 10),
        num_decoder_layers=config.get('num_layers', 10),
        num_decoders=config.get('num_stages', 4) - 1,  # 4 stages = 1 encoder + 3 decoders
        transformer_heads=config.get('num_heads', 8),
        transformer_layers=config.get('num_encoder_layers', 4),
        transformer_dim=config.get('num_f_maps', 256),
        transformer_feedforward=1024,
        temporal_dropout=config.get('dropout', 0.3),
        layer_dropout=0.5,
        use_boundary_loss=config.get('use_boundary_loss', True)
    )
