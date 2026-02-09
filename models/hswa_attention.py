"""
Hierarchical Sliding Window Attention (HSWA) for MSBATN.

Implements the paper's attention mechanism combining:
1. DualSlidingWindowAttention (DSWA) - local sparse attention with expanding/shrinking windows
2. HierarchicalTemporalAttention (HTA) - multi-scale temporal attention
3. Multi-scale aggregation (Equation 1 from paper)

Paper description:
"We present a Hierarchical Sliding Window Attention (HSWA) module that effectively 
captures temporal dependencies by combining dynamic dual-sliding window attention (DSWA)  
with hierarchical temporal attention for global context."
"""
import torch
# import hy_attention

import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class DualSlidingWindowAttention(nn.Module):
    """
    Dual Sliding Window Attention (DSWA).
    
    From paper:
    "One set of windows progressively expands (e.g., from a one-sided window of 16 up to 256,  
    for an effective receptive field of 32 to 512), while the other set of windows symmetrically 
    shrinks. Within each sliding window, attention is dilated (e.g., with rates 0, 1, 2, ...) 
    in deeper layers."
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        layer_idx: int = 0,
        total_layers: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.layer_idx = layer_idx
        self.total_layers = total_layers
        
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        # Query, Key, Value projections
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
        # Window sizes change with layer depth
        # Expanding window: 16 → 256 (receptive field 32 → 512)
        # Shrinking window: 256 → 16 (receptive field 512 → 32)
        min_window = 16
        max_window = 256
        progress = layer_idx / max(1, total_layers - 1)
        
        self.window_size_expand = int(min_window + (max_window - min_window) * progress)
        self.window_size_shrink = int(max_window - (max_window - min_window) * progress)
        
        # Dilation rate increases with layer depth (0, 1, 2, ...)
        self.dilation_rate = layer_idx if layer_idx > 0 else 0
        
    def _get_windowed_attention_mask(self, seq_len: int, window_size: int, dilation: int, device):
        """
        Create attention mask for sliding window with dilation.
        
        Args:
            seq_len: Sequence length
            window_size: Window size (one-sided)
            dilation: Dilation rate
            device: torch device
        
        Returns:
            mask: (seq_len, seq_len) boolean mask, True where attention is allowed
        """
        # Create base attention matrix
        mask = torch.zeros(seq_len, seq_len, dtype=torch.bool, device=device)
        
        for i in range(seq_len):
            # Sliding window: attend to tokens within window_size (with dilation)
            start = max(0, i - window_size)
            end = min(seq_len, i + window_size + 1)
            
            # Apply dilation
            if dilation > 0:
                indices = list(range(start, end, dilation + 1))
            else:
                indices = list(range(start, end))
            
            for j in indices:
                if 0 <= j < seq_len:
                    mask[i, j] = True
        
        return mask
    
    def forward(self, x):
        """
        Args:
            x: (B, T, d_model) input features
        
        Returns:
            output: (B, T, d_model) attended features
        """
        B, T, d_model = x.shape
        
        # Project to Q, K, V
        Q = self.q_proj(x)  # (B, T, d_model)
        K = self.k_proj(x)
        V = self.v_proj(x)
        
        # Reshape for multi-head attention
        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B, num_heads, T, head_dim)
        K = K.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, num_heads, T, T)
        
        # Create dual sliding window masks
        mask_expand = self._get_windowed_attention_mask(
            T, self.window_size_expand, self.dilation_rate, x.device
        )
        mask_shrink = self._get_windowed_attention_mask(
            T, self.window_size_shrink, self.dilation_rate, x.device
        )
        
        # Combine masks: attend if EITHER window allows
        combined_mask = mask_expand | mask_shrink  # (T, T)
        
        # Apply mask
        scores = scores.masked_fill(~combined_mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        
        # Softmax
        attn_weights = F.softmax(scores, dim=-1)  # (B, num_heads, T, T)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        output = torch.matmul(attn_weights, V)  # (B, num_heads, T, head_dim)
        
        # Reshape and project
        output = output.transpose(1, 2).contiguous().view(B, T, d_model)
        output = self.out_proj(output)
        
        return output


class HierarchicalTemporalAttention(nn.Module):
    """
    Hierarchical Temporal Attention (HTA).
    
    From paper:
    "The sequence length T_reduced is conceptually downsampled e.g., T_s = T_reduced / 2^s, 
    for scales s = 0, 1, 2, .... At each scale T_s, sparse attention is computed. 
    The attention scores from these different scales are then aggregated."
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        min_scale_size: int = 512,  # Continue until T_s >= 512
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.min_scale_size = min_scale_size
        
        # Single set of projections for all scales
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        
        # Learnable scale weights (w_s in paper Equation 1)
        # We'll determine num_scales dynamically, so use a parameter dict
        self.scale_weights = nn.ParameterDict()
        
        self.dropout = nn.Dropout(dropout)
    
    def _compute_num_scales(self, seq_len: int):
        """Compute number of scales: log2(T_reduced / min_scale_size)"""
        if seq_len <= self.min_scale_size:
            return 1
        return int(math.log2(seq_len / self.min_scale_size)) + 1
    
    def _downsample(self, x, scale):
        """
        Downsample sequence by factor 2^scale using average pooling.
        
        Args:
            x: (B, T, D)
            scale: int
        
        Returns:
            x_down: (B, T_s, D) where T_s = T / 2^scale
        """
        if scale == 0:
            return x
        
        B, T, D = x.shape
        factor = 2 ** scale
        
        # Pad if needed
        pad_len = (factor - T % factor) % factor
        if pad_len > 0:
            x = F.pad(x, (0, 0, 0, pad_len))
            T = T + pad_len
        
        # Reshape and average
        x = x.view(B, T // factor, factor, D)
        x = x.mean(dim=2)  # (B, T/factor, D)
        
        return x
    
    def _upsample(self, x, target_len):
        """
        Upsample to target length using interpolation.
        
        Args:
            x: (B, T_s, D)
            target_len: T
        
        Returns:
            x_up: (B, T, D)
        """
        B, T_s, D = x.shape
        if T_s == target_len:
            return x
        
        # Use linear interpolation
        x = x.transpose(1, 2)  # (B, D, T_s)
        x = F.interpolate(x, size=target_len, mode='linear', align_corners=False)
        x = x.transpose(1, 2)  # (B, T, D)
        
        return x
    
    def forward(self, x):
        """
        Args:
            x: (B, T, d_model)
        
        Returns:
            output: (B, T, d_model)
        """
        B, T, D = x.shape
        
        # Determine number of scales
        num_scales = self._compute_num_scales(T)
        
        # Initialize scale weights if needed
        for s in range(num_scales):
            key = f'scale_{s}'
            if key not in self.scale_weights:
                self.scale_weights[key] = nn.Parameter(torch.ones(1))
        
        # Collect attention outputs at each scale
        multi_scale_outputs = []
        
        for scale in range(num_scales):
            # Downsample
            x_down = self._downsample(x, scale)  # (B, T_s, D)
            
            # Project
            Q = self.q_proj(x_down)
            K = self.k_proj(x_down)
            V = self.v_proj(x_down)
            
            # Reshape for multi-head
            T_s = x_down.shape[1]
            Q = Q.view(B, T_s, self.num_heads, self.head_dim).transpose(1, 2)
            K = K.view(B, T_s, self.num_heads, self.head_dim).transpose(1, 2)
            V = V.view(B, T_s, self.num_heads, self.head_dim).transpose(1, 2)
            
            # Sparse attention at this scale (use every other token for efficiency)
            if T_s > 128:  # Only apply sparsity for longer sequences
                sparse_indices = torch.arange(0, T_s, 2, device=x.device)
                Q_sparse = Q[:, :, sparse_indices, :]
                K_sparse = K[:, :, sparse_indices, :]
                V_sparse = V[:, :, sparse_indices, :]
                
                scores = torch.matmul(Q_sparse, K_sparse.transpose(-2, -1)) / math.sqrt(self.head_dim)
                attn = F.softmax(scores, dim=-1)
                out_sparse = torch.matmul(attn, V_sparse)
                
                # Upsample back to T_s
                out = torch.zeros_like(V)
                out[:, :, sparse_indices, :] = out_sparse
                # Interpolate for missing positions
                for i in range(T_s):
                    if i not in sparse_indices:
                        left = (i // 2) * 2
                        right = min(left + 2, T_s - 1)
                        if left < T_s and right < T_s:
                            out[:, :, i, :] = (out[:, :, left, :] + out[:, :, right, :]) / 2
            else:
                # Full attention for short sequences
                scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
                attn = F.softmax(scores, dim=-1)
                out = torch.matmul(attn, V)
            
            # Reshape
            out = out.transpose(1, 2).contiguous().view(B, T_s, D)
            
            # Upsample back to original length
            out = self._upsample(out, T)  # (B, T, D)
            
            # Weight by scale parameter
            weight = self.scale_weights[f'scale_{scale}']
            multi_scale_outputs.append(weight * out)
        
        # Aggregate across scales (paper Equation 1)
        aggregated = torch.stack(multi_scale_outputs, dim=0).sum(dim=0)  # (B, T, D)
        
        # Normalize by sum of weights
        total_weight = sum(self.scale_weights[f'scale_{s}'] for s in range(num_scales))
        aggregated = aggregated / (total_weight + 1e-8)
        
        # Output projection
        output = self.out_proj(aggregated)
        
        return output


class HSWAAttention(nn.Module):
    """
    Hierarchical Sliding Window Attention combining DSWA and HTA.
    
    Paper description:
    "HSWA captures sufficient local details while effectively balancing the learning 
    of both local and global information."
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        layer_idx: int = 0,
        total_layers: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Dual Sliding Window Attention (local)
        self.dswa = DualSlidingWindowAttention(
            d_model, num_heads, layer_idx, total_layers, dropout
        )
        
        # Hierarchical Temporal Attention (global)
        self.hta = HierarchicalTemporalAttention(
            d_model, num_heads, dropout=dropout
        )
        
        # Fusion: combine DSWA and HTA outputs
        self.fusion = nn.Linear(d_model * 2, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
    
    def forward(self, x):
        """
        Args:
            x: (B, T, d_model)
        
        Returns:
            output: (B, T, d_model)
        """
        # Dual sliding window attention (local)
        dswa_out = self.dswa(x)
        
        # Hierarchical temporal attention (global)
        hta_out = self.hta(x)
        
        # Concatenate and fuse
        combined = torch.cat([dswa_out, hta_out], dim=-1)  # (B, T, 2*d_model)
        fused = self.fusion(combined)  # (B, T, d_model)
        
        # Residual + LayerNorm
        output = self.layer_norm(x + self.dropout(fused))
        
        return output
