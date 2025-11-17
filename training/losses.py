"""
Loss functions for temporal action segmentation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SegmentationLoss(nn.Module):
    """
    Combined loss for action segmentation
    Combines cross-entropy loss with temporal smoothness
    """

    def __init__(self, num_classes: int, tmse_weight: float = 0.15, ignore_index: int = -100):
        super().__init__()
        self.num_classes = num_classes
        self.tmse_weight = tmse_weight
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor = None):
        """
        Args:
            predictions: (B, num_classes, T) logits
            targets: (B, T) ground truth labels
            mask: (B, T) boolean mask for valid frames

        Returns:
            loss: scalar loss value
        """
        # Cross-entropy loss
        ce = self.ce_loss(predictions, targets)

        # Temporal MSE loss (smoothness constraint)
        if self.tmse_weight > 0:
            # Compute temporal differences
            tmse = 0
            for b in range(predictions.shape[0]):
                if mask is not None:
                    # Only compute on valid frames
                    valid_len = mask[b].sum().item()
                    pred = predictions[b, :, :valid_len]
                else:
                    pred = predictions[b]

                # Temporal smoothness: penalize rapid changes
                diff = pred[:, 1:] - pred[:, :-1]
                tmse += torch.mean(diff ** 2)

            tmse = tmse / predictions.shape[0]
            loss = ce + self.tmse_weight * tmse
        else:
            loss = ce

        return loss


class BoundaryLoss(nn.Module):
    """
    Loss for boundary detection
    Uses binary cross-entropy with positive class weighting
    """

    def __init__(self, pos_weight: float = 10.0):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor = None
    ):
        """
        Args:
            predictions: (B, 1, T) boundary probabilities
            targets: (B, 1, T) ground truth boundaries
            mask: (B, T) boolean mask

        Returns:
            loss: scalar loss value
        """
        # Binary cross-entropy
        bce = F.binary_cross_entropy(predictions, targets, reduction='none')

        # Apply positive class weighting
        weight = torch.where(targets > 0.5, self.pos_weight, 1.0)
        bce = bce * weight

        # Apply mask if provided
        if mask is not None:
            mask = mask.unsqueeze(1).float()  # (B, 1, T)
            bce = bce * mask
            loss = bce.sum() / mask.sum()
        else:
            loss = bce.mean()

        return loss


class MSBATNLoss(nn.Module):
    """
    Combined loss for MSBATN model
    Combines multi-stage segmentation losses and boundary loss
    """

    def __init__(
        self,
        num_classes: int,
        num_stages: int = 4,
        tmse_weight: float = 0.15,
        boundary_weight: float = 1.0,
        stage_weights: list = None
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_stages = num_stages
        self.boundary_weight = boundary_weight

        # Segmentation loss for each stage
        self.seg_loss = SegmentationLoss(num_classes, tmse_weight)

        # Boundary detection loss
        self.boundary_loss = BoundaryLoss()

        # Stage weights (later stages weighted higher)
        if stage_weights is None:
            # Linearly increasing weights for stages
            self.stage_weights = [0.5 + 0.5 * i / num_stages for i in range(num_stages + 1)]
        else:
            self.stage_weights = stage_weights

    def forward(self, outputs: dict, targets: dict):
        """
        Args:
            outputs: dict with keys:
                - 'predictions': List of (B, num_classes, T) from each stage
                - 'boundaries': (B, 1, T) boundary predictions (optional)
            targets: dict with keys:
                - 'labels': (B, T) ground truth labels
                - 'boundaries': (B, 1, T) ground truth boundaries
                - 'masks': (B, T) valid frame masks

        Returns:
            dict with total loss and individual loss components
        """
        predictions = outputs['predictions']
        gt_labels = targets['labels']
        gt_boundaries = targets['boundaries']
        masks = targets['masks']

        # Compute segmentation loss for each stage
        seg_losses = []
        for i, pred in enumerate(predictions):
            loss = self.seg_loss(pred, gt_labels, masks)
            weighted_loss = self.stage_weights[i] * loss
            seg_losses.append(weighted_loss)

        total_seg_loss = sum(seg_losses)

        # Boundary loss
        boundary_loss = 0
        if 'boundaries' in outputs and outputs['boundaries'] is not None:
            boundary_loss = self.boundary_loss(
                outputs['boundaries'],
                gt_boundaries,
                masks
            )
            total_loss = total_seg_loss + self.boundary_weight * boundary_loss
        else:
            total_loss = total_seg_loss

        return {
            'total': total_loss,
            'segmentation': total_seg_loss,
            'boundary': boundary_loss if isinstance(boundary_loss, torch.Tensor) else torch.tensor(0.0),
            'stage_losses': seg_losses
        }
