# MSBATN: Multi-Stage Boundary-Aware Transformer Network

<div align="center">

![MSBATN Demo](demo.gif)

Implementation of MSBATN for Surgical Phase Segmentation

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Paper](#) | [Documentation](#documentation) | [Quick Start](#quick-start) | [Citation](#citationhttps://arxiv.org/abs/2001.03223)

</div>

---

## 📋 Overview

This repository contains a implementation of the Multi-Stage Boundary-Aware Transformer Network (MSBATN) for temporal action segmentation in surgical videos. Our implementation faithfully reproduces the methodology described in the paper, including:

 Focal, Dice, Gaussian Cosine Similarity, and Gaussian Boundary MSE
5% Buffer Zone Boundaries: Gaussian-weighted transition regions
HSWA Attention: Hierarchical Sliding Window Attention with dual windows and multi-scale aggregation
Paper-Accurate Architecture: 256-d features, temporal dropout (0.3), 1 encoder + 3 decoders
Cholec80 Dataset: Complete data pipeline with phase annotation parsing

---

## 🎯 Key Features

### Loss Functions
Our implementation includes all four loss components from the paper:

```python
L_total = α·L_focal + β·L_dice + γ·L_cosine + δ·L_boundary
```

| Loss Component | Purpose | Weight |
|----------------|---------|--------|
| **Focal Loss** | Class imbalance handling | α = 1.0 |
| **Dice Loss** | Segment overlap optimization | β = 0.2 |
| **Gaussian Cosine** | Temporal smoothness (segment-center weighted) | γ = 0.5 |
| **Gaussian Boundary MSE** | Boundary detection (boundary-weighted, truncated) | δ = 0.5 |

### HSWA Attention
Hierarchical Sliding Window Attention combines:
- **DSWA**: Dual sliding windows (expanding 16→256, shrinking 256→16) with dilation
- **HTA**: Multi-scale temporal attention (T/2^s downsampling) with sparse computation
- **Aggregation**: Learnable scale weights for multi-scale fusion

### Boundary Computation
Unlike single-frame transitions, we use **5% buffer zones**:
- Buffer size = 5% of segment length
- Applied at segment start and end
- Optional Gaussian weighting peaked at boundaries

---

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/MSBATN.git
cd MSBATN/codes/msbatn

# Install dependencies
pip install torch torchvision numpy opencv-python pyyaml tqdm

# Optional: Install DINOv2 for feature extraction
pip install transformers
```

### Extract Features

```bash
# Extract features from Cholec80 videos
python scripts/extract_features.py \
    --dataset_root D:/Datasets/cholec80 \
    --video_dir videos \
    --output_dir features \
    --batch_size 32
```

### Train Model

```python
import torch
import yaml
from models.msbatn_paper import build_msbatn_paper
from training.losses_paper import MSBATNLoss
from data import create_dataloaders

# Load configuration
with open('configs/cholec80.yaml') as f:
    config = yaml.safe_load(f)

# Build model
model = build_msbatn_paper(config['model']).cuda()

# Create loss function
criterion = MSBATNLoss(
    num_classes=7,
    num_stages=4,
    alpha=1.0, beta=0.2, gamma=0.5, delta=0.5
)

# Load data
dataloaders = create_dataloaders(
    dataset_path='D:/Datasets/cholec80',
    batch_size=1,
    num_workers=4
)

# Training loop
optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
for batch in dataloaders['train']:
    features = batch['features'].cuda()
    
    # Forward
    outputs = model(features, return_boundary=True, return_features=True)
    targets = {
        'labels': batch['labels'].cuda(),
        'boundaries': batch['boundaries'].cuda(),
        'segments': batch['segments'],
        'masks': batch['masks'].cuda()
    }
    
    # Loss
    loss_dict = criterion(outputs, targets)
    
    # Backward
    optimizer.zero_grad()
    loss_dict['total'].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
```

### Inference

```python
model.eval()
prediction, boundaries = model.predict(features)
```

---

## 📁 Project Structure

```
MSBATN/codes/msbatn/
├── models/
│   ├── msbatn_paper.py          # Paper-accurate model ⭐
│   ├── hswa_attention.py        # HSWA implementation
│   ├── transformer_hswa.py      # HSWA transformer
│   └── tcn.py                   # TCN components
│
├── training/
│   ├── losses_paper.py          # All 4 loss functions ⭐
│   └── trainer.py               # Training loop
│
├── data/
│   ├── cholec80_dataset.py      # Cholec80 dataset ⭐
│   ├── boundary_utils.py        # 5% boundary computation ⭐
│   └── __init__.py              # Data module
│
├── scripts/
│   └── extract_features.py      # Feature extraction
│
├── configs/
│   └── cholec80.yaml            # Paper-compliant config
│
└── tests/
    └── test_data_and_losses.py  # Comprehensive tests
```

---

## 📊 Dataset

### Cholec80
Expected directory structure:
```
D:/Datasets/cholec80/
├── phase_annotations/
│   ├── video01-phase.txt
│   ├── video02-phase.txt
│   └── ...
└── features/                    # After extraction
    ├── video01.npy              # (T, 2048)
    ├── video02.npy
    └── ...
```

**7 Surgical Phases**:
1. Preparation
2. Calot Triangle Dissection
3. Clipping and Cutting
4. Gallbladder Dissection
5. Gallbladder Packaging
6. Cleaning and Coagulation
7. Gallbladder Retraction

---

## 🔬 Architecture

```
Input Video (T frames)
    ↓
[DINOv2-Reg Feature Extraction] → (T, 2048)
    ↓
[Temporal Dropout 0.3] ← Drops entire channels
    ↓
[ENCODER: 10 Acausal TCN Blocks, 256-d]
    ↓
[HSWA Transformer: 8 heads, 4 layers, NO pos encoding]
   ├─ DSWA: Dual sliding windows + dilation
   └─ HTA: Multi-scale attention + aggregation
    ↓
[DECODER 1: 10 Causal TCN Blocks]
    ↓
[DECODER 2: 10 Causal TCN Blocks]
    ↓
[DECODER 3: 10 Causal TCN Blocks]
    ↓
Final Predictions + Boundaries
```

---

## ⚙️ Configuration

Key parameters from `configs/cholec80.yaml`:

```yaml
model:
  num_classes: 7              # Cholec80 phases
  num_f_maps: 256            # Feature dimension (paper spec)
  num_stages: 4              # 1 encoder + 3 decoders
  num_layers: 10             # Per stage
  dropout: 0.3               # Temporal dropout

training:
  num_epochs: 120
  learning_rate: 0.0005
  loss_weights:
    focal_alpha: 1.0
    dice_beta: 0.2
    similarity_gamma: 0.5
    boundary_delta: 0.5
```

---

## 📈 Results

Expected performance on Cholec80 (from paper):
- **Accuracy**: ~85-90%
- **F1@50**: ~75-80%
- **Edit Distance**: Improved over baselines

---

## 🧪 Testing

Run comprehensive tests:

```bash
python tests/test_data_and_losses.py
```

**All tests passing** ✅:
- Boundary computation (5% buffer zones)
- Phase file parsing
- Dataset loading
- Collate function (variable-length batching)
- Loss functions (all 4 components)

---

## 📚 Documentation

Detailed documentation available in:
- [`walkthrough.md`](../../.gemini/antigravity/brain/ed92bec8-2407-4976-8206-3d032c94fd32/walkthrough.md) - Complete architecture and implementation
- [`implementation_checklist.md`](../../.gemini/antigravity/brain/ed92bec8-2407-4976-8206-3d032c94fd32/implementation_checklist.md) - Detailed completion status
- [`quick_reference.md`](../../.gemini/antigravity/brain/ed92bec8-2407-4976-8206-3d032c94fd32/quick_reference.md) - Code examples and usage
- [`verification_report.md`](../../.gemini/antigravity/brain/ed92bec8-2407-4976-8206-3d032c94fd32/verification_report.md) - Component verification

---

## 🔍 Key Differences from Original

| Component | Original | Paper Implementation |
|-----------|----------|---------------------|
| **Feature Dim** | 64 | **256** ✅ |
| **Dropout** | Standard 0.5 | **Temporal 0.3** ✅ |
| **Classification** | Cross-Entropy | **Focal Loss** ✅ |
| **Smoothness** | Frame MSE | **Gaussian Cosine** ✅ |
| **Boundary** | BCE | **Gaussian MSE** ✅ |
| **Boundaries** | Single frame | **5% buffers** ✅ |
| **Attention** | Standard | **HSWA** ✅ |
| **Pos. Encoding** | Yes | **Removed** ✅ |

---

## 💡 Tips

1. **Feature Extraction**: Pre-extract features before training (saves time)
2. **Batch Size**: Use 1 for variable-length videos
3. **Learning Rate**: Start with 5e-4, reduce on plateau
4. **Gradient Clipping**: Clip at 1.0 to prevent explosions
5. **Early Stopping**: Monitor validation F1@50

---

## 📄 Citation

If you use this code, please cite the original paper:

```bibtex
@article{msbatn2024,
  title={Multi-Stage Boundary-Aware Transformer Network for Surgical Phase Segmentation},
  author={Authors},
  journal={Computer Vision and Image Understanding},
  year={2024}
}
```

---

## 📧 Contact

For questions or issues:
- Open an issue on GitHub
- Email: your.email@example.com

---

## 🙏 Acknowledgements

- Original MSBATN paper authors
- Cholec80 dataset creators
- PyTorch community

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Made with ❤️ for surgical AI research**

⭐ Star this repo if you find it helpful!

</div>
