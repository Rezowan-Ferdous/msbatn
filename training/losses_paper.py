"""
Loss functions for MSBATN as described in the paper.

Implements the boundary-aware segmentation loss:
L_temporal = α·L_class + β·L_dice + γ·L_sim + δ·L_boundary

Where:
- L_class: Focal Loss for handling class imbalance
- L_dice: Dice Loss for segment overlap
- L_sim: Gaussian Cosine Similarity Loss (peaked at segment centers)
- L_boundary: Gaussian Similarity Truncated MSE (peaked at boundaries)

Paper weights: α=1.0, β=0.2, γ=0.5, δ=0.5
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance in surgical datasets.
    
    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    
    where p_t is the model's estimated probability for the true class.
    """
    
    def __init__(self, num_classes, alpha=None, gamma=2.0, reduction='mean'):
        """
        Args:
            num_classes: Number of action classes
            alpha: Balancing factor per class (tensor of shape [num_classes])
                   If None, defaults to uniform weighting
            gamma: Focusing parameter (default: 2.0)
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.reduction = reduction
        
        if alpha is None:
            self.alpha = torch.ones(num_classes)
        else:
            self.alpha = alpha
    
    def forward(self, predictions, targets):
        """
        Args:
            predictions: (B, num_classes, T) logits
            targets: (B, T) ground truth labels
        
        Returns:
            loss: scalar or (B, T) depending on reduction
        """
        # Get probabilities
        probs = F.softmax(predictions, dim=1)  # (B, num_classes, T)
        
        # Reshape for gathering
        B, C, T = predictions.shape
        probs = probs.transpose(1, 2).contiguous()  # (B, T, C)
        
        # Get probability of true class
        targets_one_hot = F.one_hot(targets, num_classes=self.num_classes).float()  # (B, T, C)
        p_t = (probs * targets_one_hot).sum(dim=2)  # (B, T)
        
        # Compute focal weight
        focal_weight = (1 - p_t) ** self.gamma
        
        # Cross entropy
        ce_loss = F.cross_entropy(
            predictions.view(B * T, C),
            targets.view(B * T),
            reduction='none'
        ).view(B, T)
        
        # Apply alpha balancing if specified
        if self.alpha is not None:
            alpha_t = self.alpha[targets].to(predictions.device)  # (B, T)
            focal_loss = alpha_t * focal_weight * ce_loss
        else:
            focal_loss = focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class DiceLoss(nn.Module):
    """
    Dice Loss for emphasizing overlap between predicted and ground truth segments.
    
    Dice Coefficient = 2 * |A ∩ B| / (|A| + |B|)
    Dice Loss = 1 - Dice Coefficient
    """
    
    def __init__(self, smooth=1.0):
        """
        Args:
            smooth: Smoothing factor to avoid division by zero
        """
        super().__init__()
        self.smooth = smooth
    
    def forward(self, predictions, targets):
        """
        Args:
            predictions: (B, num_classes, T) logits
            targets: (B, T) ground truth labels
        
        Returns:
            loss: scalar Dice loss
        """
        # Get probabilities
        probs = F.softmax(predictions, dim=1)  # (B, num_classes, T)
        
        # Convert targets to one-hot
        num_classes = predictions.shape[1]
        targets_one_hot = F.one_hot(targets, num_classes=num_classes)  # (B, T, C)
        targets_one_hot = targets_one_hot.transpose(1, 2).float()  # (B, C, T)
        
        # Compute Dice coefficient per class
        intersection = (probs * targets_one_hot).sum(dim=2)  # (B, C)
        union = probs.sum(dim=2) + targets_one_hot.sum(dim=2)  # (B, C)
        
        dice_coeff = (2. * intersection + self.smooth) / (union + self.smooth)
        
        # Average across classes and batch
        dice_loss = 1 - dice_coeff.mean()
        
        return dice_loss


class GaussianCosineLoss(nn.Module):
    """
    Gaussian Cosine Similarity Loss for temporal consistency.
    
    Encourages feature similarity within action segments, weighted by a Gaussian
    function peaked at the segment center and diminishing towards boundaries.
    
    L_sim = Σ(t=1 to T-1) G(t, t+1) * (1 - cos(f_t, f_{t+1}))
    
    where G(t) = exp(-(t - c)² / (2σ²)) is centered at segment center 'c'.
    """
    
    def __init__(self, feature_dim=256):
        """
        Args:
            feature_dim: Dimension of feature vectors
        """
        super().__init__()
        self.feature_dim = feature_dim
    
    def compute_segment_gaussians(self, segments, T, device):
        """
        Compute Gaussian weights for each frame based on distance from segment centers.
        
        Args:
            segments: List of lists of tuples [(start, end, action_class), ...]
                      One list per batch item
            T: Total number of frames
            device: torch device
        
        Returns:
            gaussians: (B, T) Gaussian weights
        """
        B = len(segments)
        gaussians = torch.zeros(B, T, device=device)
        
        for b, segment_list in enumerate(segments):
            for (start, end, action_class) in segment_list:
                segment_length = end - start
                center = (start + end) / 2.0
                sigma = segment_length / 6.0  # σ chosen so 3σ covers half segment
                
                # Compute Gaussian for frames in this segment
                for t in range(start, min(end, T)):
                    gaussians[b, t] = np.exp(-((t - center) ** 2) / (2 * sigma ** 2))
        
        return gaussians
    
    def forward(self, features, segments):
        """
        Args:
            features: (B, feature_dim, T) frame-wise feature representations
            segments: List of segment lists for each batch item
        
        Returns:
            loss: scalar Gaussian cosine similarity loss
        """
        B, D, T = features.shape
        device = features.device
        
        # Compute Gaussian weights
        gaussians = self.compute_segment_gaussians(segments, T, device)  # (B, T)
        
        # Compute cosine similarity between consecutive frames
        features = F.normalize(features, p=2, dim=1)  # Normalize to unit vectors
        
        # features[:, :, :-1]: (B, D, T-1), features[:, :, 1:]: (B, D, T-1)
        cos_sim = (features[:, :, :-1] * features[:, :, 1:]).sum(dim=1)  # (B, T-1)
        
        # Apply Gaussian weighting (use average of Gaussians at t and t+1)
        weights = (gaussians[:, :-1] + gaussians[:, 1:]) / 2.0  # (B, T-1)
        
        # Compute weighted loss: high weight at segment centers
        dissimilarity = 1 - cos_sim  # (B, T-1)
        weighted_loss = weights * dissimilarity
        
        return weighted_loss.mean()


class GaussianBoundaryMSE(nn.Module):
    """
    Gaussian Similarity Truncated MSE Loss for boundary detection.
    
    Penalizes boundary prediction errors with Gaussian weighting peaked
    at actual boundary positions (segment start/end frames).
    
    L_boundary = Σ(t=1 to T) G_boundary(t) · min((b̂_t - b_t)², τ)
    
    where G_boundary(t) has highest values at annotated boundary frames.
    """
    
    def __init__(self, truncation_threshold=1.0):
        """
        Args:
            truncation_threshold: τ, limits influence of large errors
        """
        super().__init__()
        self.tau = truncation_threshold
    
    def compute_boundary_gaussians(self, segments, T, device, sigma=2.0):
        """
        Compute Gaussian weights peaked at segment boundaries.
        
        Args:
            segments: List of segment lists [(start, end, action_class), ...]
            T: Total frames
            device: torch device
            sigma: Gaussian width
        
        Returns:
            gaussians: (B, T) Gaussian weights peaked at boundaries
        """
        B = len(segments)
        gaussians = torch.zeros(B, T, device=device)
        
        for b, segment_list in enumerate(segments):
            for (start, end, action_class) in segment_list:
                # Gaussian at segment start
                for t in range(max(0, start - 10), min(T, start + 10)):
                    gaussians[b, t] += np.exp(-((t - start) ** 2) / (2 * sigma ** 2))
                
                # Gaussian at segment end
                for t in range(max(0, end - 10), min(T, end + 10)):
                    gaussians[b, t] += np.exp(-((t - end) ** 2) / (2 * sigma ** 2))
        
        # Normalize
        gaussians = gaussians / (gaussians.max() + 1e-8)
        
        return gaussians
    
    def forward(self, predictions, targets, segments):
        """
        Args:
            predictions: (B, 1, T) predicted boundary probabilities
            targets: (B, 1, T) ground truth boundary labels (0-1 values)
            segments: List of segment lists for Gaussian computation
        
        Returns:
            loss: scalar boundary MSE loss
        """
        B, _, T = predictions.shape
        device = predictions.device
        
        # Compute Gaussian weights
        gaussians = self.compute_boundary_gaussians(segments, T, device)  # (B, T)
        gaussians = gaussians.unsqueeze(1)  # (B, 1, T)
        
        # Compute truncated MSE
        mse = (predictions - targets) ** 2  # (B, 1, T)
        truncated_mse = torch.clamp(mse, max=self.tau)
        
        # Apply Gaussian weighting
        weighted_loss = gaussians * truncated_mse
        
        return weighted_loss.mean()


class MSBATNLoss(nn.Module):
    """
    Combined Boundary-Aware Segmentation Loss for MSBATN.
    
    L_temporal = α·L_class + β·L_dice + γ·L_sim + δ·L_boundary
    
    Paper weights: α=1.0, β=0.2, γ=0.5, δ=0.5
    """
    
    def __init__(
        self,
        num_classes,
        num_stages=4,
        alpha=1.0,
        beta=0.2,
        gamma=0.5,
        delta=0.5,
        focal_gamma=2.0,
        stage_weights=None
    ):
        """
        Args:
            num_classes: Number of action classes
            num_stages: Number of refinement stages (1 encoder + 3 decoders = 4)
            alpha: Weight for classification (Focal) loss
            beta: Weight for Dice loss
            gamma: Weight for Gaussian Cosine Similarity loss
            delta: Weight for Gaussian Boundary MSE loss
            focal_gamma: Focusing parameter for Focal Loss
            stage_weights: Weights for each stage (default: linearly increasing)
        """
        super().__init__()
        self.num_classes = num_classes
        self.num_stages = num_stages
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        
        # Loss components
        self.focal_loss = FocalLoss(num_classes, gamma=focal_gamma)
        self.dice_loss = DiceLoss()
        self.gaussian_cosine_loss = GaussianCosineLoss()
        self.gaussian_boundary_loss = GaussianBoundaryMSE()
        
        # Stage weights (later stages weighted higher)
        if stage_weights is None:
            self.stage_weights = [0.5 + 0.5 * i / num_stages for i in range(num_stages)]
        else:
            self.stage_weights = stage_weights
    
    def forward(self, outputs, targets):
        """
        Args:
            outputs: dict with keys:
                - 'predictions': List of (B, num_classes, T) from each stage
                - 'boundaries': (B, 1, T) boundary predictions
                - 'features': (B, feature_dim, T) for similarity loss
            targets: dict with keys:
                - 'labels': (B, T) ground truth action labels
                - 'boundaries': (B, 1, T) ground truth boundaries
                - 'segments': List of segment lists [(start, end, class), ...]
                - 'masks': (B, T) valid frame masks
        
        Returns:
            dict with total loss and individual components
        """
        predictions = outputs['predictions']
        gt_labels = targets['labels']
        gt_boundaries = targets['boundaries']
        segments = targets['segments']
        masks = targets.get('masks', None)
        
        # Compute losses for each stage
        total_focal = 0
        total_dice = 0
        stage_losses = []
        
        for i, pred in enumerate(predictions):
            # Focal loss (classification)
            focal = self.focal_loss(pred, gt_labels)
            
            # Dice loss (overlap)
            dice = self.dice_loss(pred, gt_labels)
            
            # Weighted by stage
            weighted_loss = self.stage_weights[i] * (self.alpha * focal + self.beta * dice)
            stage_losses.append(weighted_loss)
            
            total_focal += focal
            total_dice += dice
        
        total_seg_loss = sum(stage_losses)
        
        # Gaussian Cosine Similarity Loss (only on final stage features)
        if 'features' in outputs:
            sim_loss = self.gaussian_cosine_loss(outputs['features'], segments)
        else:
            sim_loss = torch.tensor(0.0, device=predictions[0].device)
        
        # Gaussian Boundary MSE Loss
        if 'boundaries' in outputs and outputs['boundaries'] is not None:
            boundary_loss = self.gaussian_boundary_loss(
                outputs['boundaries'],
                gt_boundaries,
                segments
            )
        else:
            boundary_loss = torch.tensor(0.0, device=predictions[0].device)
        
        # Total loss
        total_loss = total_seg_loss + self.gamma * sim_loss + self.delta * boundary_loss
        
        return {
            'total': total_loss,
            'focal': total_focal / len(predictions),
            'dice': total_dice / len(predictions),
            'similarity': sim_loss,
            'boundary': boundary_loss,
            'segmentation': total_seg_loss,
            'stage_losses': stage_losses
        }
