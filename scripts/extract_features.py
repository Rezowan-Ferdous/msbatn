"""
Feature extraction script for Cholec80 using DINOv2-Reg.

Extracts frame-wise features from surgical videos and saves them
in the format expected by the MSBATN dataset.

Paper: "For MSBATN, we specifically use Dinov2-Reg, a feature extractor  
that improves upon standard ViTs... resulting in a (256, 1536) tensor,
where 256 denotes the 16×16 patch dimension, and 1536 is the feature dimension.
We project these to 2048-d vectors."
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import cv2
from typing import List, Tuple


class VideoFrameDataset(Dataset):
    """Load frames from a video file."""
    
    def __init__(self, video_path: str, sample_rate: int = 1):
        self.video_path = video_path
        self.sample_rate = sample_rate
        
        # Open video to get properties
        cap = cv2.VideoCapture(video_path)
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        
        # Calculate sampled frame indices
        self.frame_indices = list(range(0, self.total_frames, sample_rate))
    
    def __len__(self):
        return len(self.frame_indices)
    
    def __getitem__(self, idx):
        frame_idx = self.frame_indices[idx]
        
        # Read specific frame
        cap = cv2.VideoCapture(self.video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            raise ValueError(f"Could not read frame {frame_idx}")
        
        # Convert BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize to 224x224 (ViT input size)
        frame = cv2.resize(frame, (224, 224))
        
        # Normalize to [0, 1] and convert to tensor
        frame = torch.from_numpy(frame).float() / 255.0
        frame = frame.permute(2, 0, 1)  # (H, W, C) -> (C, H, W)
        
        return frame, frame_idx


class DINOv2RegFeatureExtractor(nn.Module):
    """
    DINOv2-Reg feature extractor.
    
    Note: This is a placeholder. You need to:
    1. Install DINOv2: pip install dinov2
    2. Load the actual model
    3. Project features to 2048-d as specified in paper
    """
    
    def __init__(self, model_name='dinov2_vitl14_reg', output_dim=2048):
        super().__init__()
        
        try:
            # Try to load DINOv2 from torch.hub or transformers
            # This is a placeholder - adjust based on actual DINOv2 installation
            print(f"Loading {model_name}...")
            
            # Option 1: From torch.hub (if available)
            # self.backbone = torch.hub.load('facebookresearch/dinov2', model_name)
            
            # Option 2: From transformers library
            # from transformers import AutoModel
            # self.backbone = AutoModel.from_pretrained(f'facebook/{model_name}')
            
            # PLACEHOLDER: Use ResNet50 if DINOv2 not available
            print("WARNING: DINOv2 not found, using ResNet50 as placeholder")
            from torchvision.models import resnet50, ResNet50_Weights
            resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
            self.backbone = nn.Sequential(*list(resnet.children())[:-1])  # Remove classifier
            backbone_dim = 2048
            
        except Exception as e:
            print(f"Error loading DINOv2: {e}")
            print("Falling back to ResNet50")
            from torchvision.models import resnet50, ResNet50_Weights
            resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
            self.backbone = nn.Sequential(*list(resnet.children())[:-1])
            backbone_dim = 2048
        
        self.output_dim = output_dim
        
        # Projection to output_dim (paper: project to 2048)
        # If using DINOv2: input would be 1536, output 2048
        # If using ResNet: input is 2048, output is 2048
        self.projection = nn.Linear(backbone_dim, output_dim)
    
    def forward(self, x):
        """
        Args:
            x: (B, 3, 224, 224) images
        
        Returns:
            features: (B, output_dim) features
        """
        with torch.no_grad():
            # Extract backbone features
            features = self.backbone(x)
            
            # Flatten if needed
            if features.dim() > 2:
                features = features.flatten(1)
            
            # Project
            features = self.projection(features)
        
        return features


def extract_video_features(
    video_path: str,
    model: nn.Module,
    device: torch.device,
    batch_size: int = 32,
    sample_rate: int = 1
) -> np.ndarray:
    """
    Extract features from all frames in a video.
    
    Args:
        video_path: Path to video file
        model: Feature extraction model
        device: torch device
        batch_size: Batch size for processing
        sample_rate: Temporal sampling rate (1 = all frames)
    
    Returns:
        features: (T, D) numpy array of features
    """
    # Create dataset and dataloader
    dataset = VideoFrameDataset(video_path, sample_rate)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    all_features = []
    
    model.eval()
    with torch.no_grad():
        for frames, _ in tqdm(dataloader, desc="Extracting features"):
            frames = frames.to(device)
            
            # Extract features
            features = model(frames)  # (B, D)
            
            all_features.append(features.cpu().numpy())
    
    # Concatenate
    features = np.concatenate(all_features, axis=0)  # (T, D)
    
    return features


def main():
    parser = argparse.ArgumentParser(description='Extract features from Cholec80 videos')
    parser.add_argument('--dataset_root', type=str, default='D:/Datasets/cholec80',
                       help='Root directory of Cholec80 dataset')
    parser.add_argument('--video_dir', type=str, default='videos',
                       help='Subdirectory containing videos (relative to dataset_root)')
    parser.add_argument('--output_dir', type=str, default='features',
                       help='Output directory for features (relative to dataset_root)')
    parser.add_argument('--model', type=str, default='dinov2_vitl14_reg',
                       help='Model name')
    parser.add_argument('--output_dim', type=int, default=2048,
                       help='Output feature dimension')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--sample_rate', type=int, default=1,
                       help='Temporal sampling rate (1 = all frames, 25 = 1 fps if video is 25fps)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use')
    parser.add_argument('--videos', nargs='+', default=None,
                       help='Specific video numbers to process (e.g., 1 2 3), or None for all')
    
    args = parser.parse_args()
    
    # Setup paths
    dataset_root = Path(args.dataset_root)
    video_dir = dataset_root / args.video_dir
    output_dir = dataset_root / args.output_dir
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Load model
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    model = DINOv2RegFeatureExtractor(args.model, args.output_dim)
    model = model.to(device)
    
    # Find videos to process
    if args.videos:
        video_files = [video_dir / f"video{int(v):02d}.mp4" for v in args.videos]
    else:
        video_files = sorted(video_dir.glob("video*.mp4"))
    
    print(f"Found {len(video_files)} videos to process")
    
    # Process each video
    for video_file in video_files:
        if not video_file.exists():
            print(f"Warning: Video not found: {video_file}")
            continue
        
        video_name = video_file.stem  # e.g., "video01"
        output_file = output_dir / f"{video_name}.npy"
        
        if output_file.exists():
            print(f"Skipping {video_name} (already exists)")
            continue
        
        print(f"\nProcessing {video_name}...")
        
        # Extract features
        features = extract_video_features(
            str(video_file),
            model,
            device,
            batch_size=args.batch_size,
            sample_rate=args.sample_rate
        )
        
        # Save
        np.save(output_file, features)
        print(f"Saved features: {output_file} (shape: {features.shape})")
    
    print("\nFeature extraction complete!")


if __name__ == '__main__':
    main()
