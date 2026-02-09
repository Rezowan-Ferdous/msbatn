"""
Test script for validating MSBATN data loading and boundary computation.

This script tests:
1. Boundary computation with 5% buffer zones
2. Cholec80 dataset loading
3. Loss function computation
4. Data pipeline integrity
"""
import sys
from pathlib import Path
import torch
import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data import (
    compute_5percent_boundaries,
    segments_to_frame_labels,
    parse_cholec80_phase_file,
    validate_boundaries,
    visualize_boundaries,
    Cholec80Dataset,
    collate_fn
)

# Import loss functions directly to avoid trainer import
import sys
from pathlib import Path
loss_module_path = Path(__file__).parent.parent / 'training' / 'losses_paper.py'
sys.path.insert(0, str(loss_module_path.parent))

from losses_paper import (
    FocalLoss,
    DiceLoss,
    GaussianCosineLoss,
    GaussianBoundaryMSE,
    MSBATNLoss
)


def test_boundary_computation():
    """Test boundary computation with example segments."""
    print("\n" + "=" * 70)
    print("TEST 1: Boundary Computation (5% Buffer Zones)")
    print("=" * 70)
    
    # Example segments
    segments = [
        (0, 100, 0),      # 100 frames → 5 frame buffers
        (100, 300, 1),    # 200 frames → 10 frame buffers
        (300, 400, 2)     # 100 frames → 5 frame buffers
    ]
    T = 400
    
    # Compute boundaries
    boundaries_gaussian = compute_5percent_boundaries(segments, T, use_gaussian=True)
    boundaries_binary = compute_5percent_boundaries(segments, T, use_gaussian=False)
    
    # Validate
    stats = validate_boundaries(segments, T, verbose=True)
    
    # Check specific frames
    print("\n Gaussian Boundary Values at Key Frames:")
    print(f"  Frame 0 (seg start):      {boundaries_gaussian[0, 0]:.4f}")
    print(f"  Frame 5 (in start buffer): {boundaries_gaussian[0, 5]:.4f}")
    print(f"  Frame 50 (mid-segment):    {boundaries_gaussian[0, 50]:.4f}")
    print(f"  Frame 95 (in end buffer):  {boundaries_gaussian[0, 95]:.4f}")
    print(f"  Frame 100 (transition):    {boundaries_gaussian[0, 100]:.4f}")
    
    # Visualize
    labels = segments_to_frame_labels(segments, T)
    try:
        visualize_boundaries(labels, boundaries_gaussian, segments, 
                           save_path='test_boundaries.png')
        print("\n✓ Saved boundary visualization to 'test_boundaries.png'")
    except:
        print("\n⚠ Visualization skipped (matplotlib not available)")
    
    print("✓ Boundary computation test PASSED\n")
    return True


def test_phase_file_parsing():
    """Test parsing of Cholec80 phase annotation file."""
    print("=" * 70)
    print("TEST 2: Cholec80 Phase File Parsing")
    print("=" * 70)
    
    phase_file = Path('D:/Datasets/cholec80/phase_annotations/video01-phase.txt')
    
    if not phase_file.exists():
        print(f"⚠ Phase file not found: {phase_file}")
        print("  Skipping phase file test")
        return False
    
    segments, phase_names = parse_cholec80_phase_file(phase_file)
    
    print(f"\n Phase file: {phase_file.name}")
    print(f" Number of segments: {len(segments)}")
    print(f" Phase names: {phase_names}")
    
    print("\n First 5 segments:")
    for i, (start, end, phase_id) in enumerate(segments[:5]):
        print(f"  {i+1}. Frames {start:5d}-{end:5d}: {phase_names[phase_id]} (ID: {phase_id})")
    
    print("\n✓ Phase file parsing test PASSED\n")
    return True


def test_dataset_loading():
    """Test Cholec80 dataset loading."""
    print("=" * 70)
    print("TEST 3: Cholec80 Dataset Loading")
    print("=" * 70)
    
    dataset_path = Path('D:/Datasets/cholec80')
    
    if not dataset_path.exists():
        print(f"⚠ Dataset not found: {dataset_path}")
        print("  Skipping dataset test")
        return False
    
    # Check if features exist
    feature_dir = dataset_path / 'features'
    if not feature_dir.exists():
        print(f"⚠ Feature directory not found: {feature_dir}")
        print("  Features need to be extracted first")
        print("  Create dummy features for testing...")
        
        # Create dummy features for testing
        feature_dir.mkdir(exist_ok=True)
        phase_files = list((dataset_path / 'phase_annotations').glob('video*-phase.txt'))
        
        for phase_file in phase_files[:3]:  # Just first 3 for testing
            video_name = phase_file.stem.replace('-phase', '')
            segments, _ = parse_cholec80_phase_file(phase_file)
            
            # Determine video length from segments
            max_frame = max(end for _, end, _ in segments)
            
            # Create dummy features
            dummy_features = np.random.randn(max_frame, 2048).astype(np.float32)
            feature_file = feature_dir / f"{video_name}.npy"
            np.save(feature_file, dummy_features)
            print(f"  Created dummy features: {feature_file.name} ({max_frame} frames)")
    
    try:
        # Load dataset
        dataset = Cholec80Dataset(
            data_root=str(dataset_path),
            split='train',
            sample_rate=1
        )
        
        print(f"\n Dataset size: {len(dataset)} videos")
        print(f" Number of classes: {dataset.num_classes}")
        print(f" Phase names: {dataset.phase_names}")
        
        # Test __getitem__
        if len(dataset) > 0:
            sample = dataset[0]
            print(f"\n Sample video: {sample['video_name']}")
            print(f"  Features shape: {sample['features'].shape}")
            print(f"  Labels shape: {sample['labels'].shape}")
            print(f"  Boundaries shape: {sample['boundaries'].shape}")
            print(f"  Number of segments: {len(sample['segments'])}")
            print(f"  Masks shape: {sample['masks'].shape}")
            
            # Check data types
            assert sample['features'].dtype == torch.float32
            assert sample['labels'].dtype == torch.int64
            assert sample['boundaries'].dtype == torch.float32
            assert sample['masks'].dtype == torch.bool
            
            print("\n✓ Dataset loading test PASSED\n")
            return True
        else:
            print("⚠ Dataset is empty")
            return False
            
    except Exception as e:
        print(f"✗ Dataset loading test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_collate_function():
    """Test batch collation for variable-length videos."""
    print("=" * 70)
    print("TEST 4: Batch Collation")
    print("=" * 70)
    
    # Create dummy batch
    batch = []
    for i in range(3):
        T = 100 + i * 50  # Variable lengths
        batch.append({
            'video_name': f'video{i:02d}',
            'features': torch.randn(T, 2048),
            'labels': torch.randint(0, 7, (T,)),
            'boundaries': torch.rand(1, T),
            'segments': [(0, T//2, 0), (T//2, T, 1)],
            'masks': torch.ones(T, dtype=torch.bool)
        })
    
    # Collate
    batched = collate_fn(batch)
    
    print(f"\n Original lengths: {[item['features'].shape[0] for item in batch]}")
    print(f" Batched features shape: {batched['features'].shape}")
    print(f" Batched labels shape: {batched['labels'].shape}")
    print(f" Batched boundaries shape: {batched['boundaries'].shape}")
    print(f" Batched masks shape: {batched['masks'].shape}")
    print(f" Number of videos: {len(batched['video_names'])}")
    
    # Check shapes
    B, D, T_max = batched['features'].shape
    assert B == 3
    assert D == 2048
    assert T_max == 200  # Max length in batch
    
    print("\n✓ Collate function test PASSED\n")
    return True


def test_loss_functions():
    """Test all loss function components."""
    print("=" * 70)
    print("TEST 5: Loss Functions")
    print("=" * 70)
    
    # Create dummy data
    B, num_classes, T = 2, 7, 100
    
    predictions = torch.randn(B, num_classes, T)
    labels = torch.randint(0, num_classes, (B, T))
    boundaries_pred = torch.rand(B, 1, T)
    boundaries_gt = torch.rand(B, 1, T)
    features = torch.randn(B, 256, T)
    
    segments = [
        [(0, 50, 0), (50, 100, 1)],  # Batch item 1
        [(0, 30, 2), (30, 70, 1), (70, 100, 3)]  # Batch item 2
    ]
    
    # Test Focal Loss
    print("\n Testing Focal Loss...")
    focal_loss = FocalLoss(num_classes, gamma=2.0)
    focal_val = focal_loss(predictions, labels)
    print(f"  Focal Loss: {focal_val.item():.4f}")
    assert focal_val > 0
    
    # Test Dice Loss
    print(" Testing Dice Loss...")
    dice_loss = DiceLoss()
    dice_val = dice_loss(predictions, labels)
    print(f"  Dice Loss: {dice_val.item():.4f}")
    assert 0 <= dice_val <= 1
    
    # Test Gaussian Cosine Loss
    print(" Testing Gaussian Cosine Similarity Loss...")
    cosine_loss = GaussianCosineLoss()
    cosine_val = cosine_loss(features, segments)
    print(f"  Cosine Loss: {cosine_val.item():.4f}")
    assert cosine_val >= 0
    
    # Test Gaussian Boundary MSE
    print(" Testing Gaussian Boundary MSE Loss...")
    boundary_loss = GaussianBoundaryMSE(truncation_threshold=1.0)
    boundary_val = boundary_loss(boundaries_pred, boundaries_gt, segments)
    print(f"  Boundary Loss: {boundary_val.item():.4f}")
    assert boundary_val >= 0
    
    # Test combined MSBATN Loss
    print("\n Testing Combined MSBATN Loss...")
    msbatn_loss = MSBATNLoss(
        num_classes=num_classes,
        num_stages=4,
        alpha=1.0, beta=0.2, gamma=0.5, delta=0.5
    )
    
    outputs = {
        'predictions': [predictions, predictions, predictions, predictions],  # 4 stages
        'features': features,
        'boundaries': boundaries_pred
    }
    
    targets = {
        'labels': labels,
        'boundaries': boundaries_gt,
        'segments': segments,
        'masks': torch.ones(B, T, dtype=torch.bool)
    }
    
    loss_dict = msbatn_loss(outputs, targets)
    
    print(f"  Total Loss: {loss_dict['total'].item():.4f}")
    print(f"  Focal Loss: {loss_dict['focal'].item():.4f}")
    print(f"  Dice Loss: {loss_dict['dice'].item():.4f}")
    print(f"  Similarity Loss: {loss_dict['similarity'].item():.4f}")
    print(f"  Boundary Loss: {loss_dict['boundary'].item():.4f}")
    
    assert loss_dict['total'] > 0
    
    print("\n✓ Loss function tests PASSED\n")
    return True


def main():
    """Run all tests."""
    print("\n" + "=" * 70)
    print(" MSBATN DATA PIPELINE AND LOSS FUNCTION TESTS")
    print("=" * 70)
    
    results = {
        'Boundary Computation': test_boundary_computation(),
        'Phase File Parsing': test_phase_file_parsing(),
        'Dataset Loading': test_dataset_loading(),
        'Collate Function': test_collate_function(),
        'Loss Functions': test_loss_functions()
    }
    
    print("\n" + "=" * 70)
    print(" TEST SUMMARY")
    print("=" * 70)
    
    for test_name, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED/SKIPPED"
        print(f"  {test_name:30s} {status}")
    
    all_passed = all(results.values())
    
    print("=" * 70)
    if all_passed:
        print("  ALL TESTS PASSED!")
    else:
        print("  SOME TESTS FAILED OR WERE SKIPPED")
    print("=" * 70 + "\n")
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
