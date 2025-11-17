"""
Evaluation metrics for temporal action segmentation
Includes frame-wise accuracy, edit distance, F1 scores, etc.
"""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from typing import List, Dict
import warnings

warnings.filterwarnings('ignore')


def compute_metrics(predictions: List, targets: List, num_classes: int) -> Dict:
    """
    Compute comprehensive evaluation metrics

    Args:
        predictions: List of predicted labels
        targets: List of ground truth labels
        num_classes: Number of action classes

    Returns:
        Dictionary with various metrics
    """
    predictions = np.array(predictions)
    targets = np.array(targets)

    # Frame-wise accuracy
    accuracy = accuracy_score(targets, predictions)

    # F1 scores
    f1_macro = f1_score(targets, predictions, average='macro', zero_division=0)
    f1_weighted = f1_score(targets, predictions, average='weighted', zero_division=0)

    # Per-class F1 scores
    f1_per_class = f1_score(targets, predictions, average=None, zero_division=0)

    # Edit distance
    edit_dist = edit_distance(predictions, targets)

    # F1@k scores (segment-level)
    f1_10 = segment_level_f1(predictions, targets, overlap=0.10)
    f1_25 = segment_level_f1(predictions, targets, overlap=0.25)
    f1_50 = segment_level_f1(predictions, targets, overlap=0.50)

    return {
        'accuracy': accuracy,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'f1_per_class': f1_per_class.tolist(),
        'edit_distance': edit_dist,
        'f1@10': f1_10,
        'f1@25': f1_25,
        'f1@50': f1_50
    }


def edit_distance(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Compute normalized edit distance (Levenshtein distance)
    between predicted and ground truth segmentations

    Args:
        predictions: Predicted labels
        targets: Ground truth labels

    Returns:
        Normalized edit distance (0-1, lower is better)
    """
    # Convert to segment representation
    pred_segments = labels_to_segments(predictions)
    target_segments = labels_to_segments(targets)

    # Compute Levenshtein distance
    m, n = len(pred_segments), len(target_segments)

    # Dynamic programming matrix
    dp = np.zeros((m + 1, n + 1))

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_segments[i - 1] == target_segments[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],      # deletion
                    dp[i][j - 1],      # insertion
                    dp[i - 1][j - 1]   # substitution
                )

    # Normalize by length of ground truth
    return dp[m][n] / max(m, n)


def labels_to_segments(labels: np.ndarray) -> List:
    """
    Convert frame-wise labels to segment representation

    Args:
        labels: (T,) array of labels

    Returns:
        List of segment labels (removing consecutive duplicates)
    """
    if len(labels) == 0:
        return []

    segments = [labels[0]]
    for label in labels[1:]:
        if label != segments[-1]:
            segments.append(label)

    return segments


def segment_level_f1(
    predictions: np.ndarray,
    targets: np.ndarray,
    overlap: float = 0.5
) -> float:
    """
    Compute segment-level F1 score with temporal overlap threshold

    Args:
        predictions: Predicted labels
        targets: Ground truth labels
        overlap: Minimum IoU threshold for positive match

    Returns:
        F1 score at given overlap threshold
    """
    # Get segments with start and end indices
    pred_segments = get_segments_with_indices(predictions)
    target_segments = get_segments_with_indices(targets)

    # Compute IoU for each pair
    tp = 0
    fp = 0
    matched_targets = set()

    for pred_seg in pred_segments:
        pred_label, pred_start, pred_end = pred_seg
        best_iou = 0
        best_match = None

        for i, target_seg in enumerate(target_segments):
            target_label, target_start, target_end = target_seg

            # Only consider same class
            if pred_label != target_label:
                continue

            # Compute IoU
            intersection = max(0, min(pred_end, target_end) - max(pred_start, target_start))
            union = max(pred_end, target_end) - min(pred_start, target_start)
            iou = intersection / union if union > 0 else 0

            if iou > best_iou:
                best_iou = iou
                best_match = i

        if best_iou >= overlap and best_match not in matched_targets:
            tp += 1
            matched_targets.add(best_match)
        else:
            fp += 1

    fn = len(target_segments) - len(matched_targets)

    # Compute F1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return f1


def get_segments_with_indices(labels: np.ndarray) -> List:
    """
    Get segments with their start and end frame indices

    Args:
        labels: (T,) array of labels

    Returns:
        List of (label, start_idx, end_idx) tuples
    """
    if len(labels) == 0:
        return []

    segments = []
    current_label = labels[0]
    start_idx = 0

    for i in range(1, len(labels)):
        if labels[i] != current_label:
            segments.append((current_label, start_idx, i))
            current_label = labels[i]
            start_idx = i

    # Add final segment
    segments.append((current_label, start_idx, len(labels)))

    return segments


def get_classification_report(predictions: List, targets: List, class_names: List = None) -> str:
    """
    Get detailed classification report

    Args:
        predictions: Predicted labels
        targets: Ground truth labels
        class_names: Optional list of class names

    Returns:
        String report
    """
    return classification_report(
        targets,
        predictions,
        target_names=class_names,
        zero_division=0
    )
