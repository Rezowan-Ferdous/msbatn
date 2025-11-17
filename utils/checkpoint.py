"""
Checkpoint management utilities
"""
import os
import torch
import glob
from typing import Optional, Dict, List


def get_latest_checkpoint(checkpoint_dir: str) -> Optional[str]:
    """
    Get path to latest checkpoint

    Args:
        checkpoint_dir: Directory containing checkpoints

    Returns:
        Path to latest checkpoint or None
    """
    latest_path = os.path.join(checkpoint_dir, 'latest.pth')

    if os.path.exists(latest_path):
        return latest_path

    return None


def get_best_checkpoint(checkpoint_dir: str) -> Optional[str]:
    """
    Get path to best checkpoint

    Args:
        checkpoint_dir: Directory containing checkpoints

    Returns:
        Path to best checkpoint or None
    """
    best_path = os.path.join(checkpoint_dir, 'best.pth')

    if os.path.exists(best_path):
        return best_path

    return None


def list_checkpoints(checkpoint_dir: str) -> List[str]:
    """
    List all checkpoints in directory

    Args:
        checkpoint_dir: Directory containing checkpoints

    Returns:
        List of checkpoint paths
    """
    if not os.path.exists(checkpoint_dir):
        return []

    checkpoints = glob.glob(os.path.join(checkpoint_dir, '*.pth'))
    checkpoints.sort(key=os.path.getmtime, reverse=True)

    return checkpoints


def load_checkpoint(checkpoint_path: str, device: torch.device) -> Dict:
    """
    Load checkpoint file

    Args:
        checkpoint_path: Path to checkpoint
        device: Device to load checkpoint to

    Returns:
        Checkpoint dictionary
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    return checkpoint


def get_checkpoint_info(checkpoint_path: str) -> Dict:
    """
    Get information about a checkpoint without fully loading it

    Args:
        checkpoint_path: Path to checkpoint

    Returns:
        Dictionary with checkpoint metadata
    """
    if not os.path.exists(checkpoint_path):
        return {}

    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    info = {
        'epoch': checkpoint.get('epoch', 'N/A'),
        'val_loss': checkpoint.get('val_loss', 'N/A'),
        'val_acc': checkpoint.get('val_acc', 'N/A'),
        'config': checkpoint.get('config', {}),
        'file_size_mb': os.path.getsize(checkpoint_path) / (1024 * 1024)
    }

    return info
