# MSBATN - Multi-Staged Boundary Aware Transformer Network

A scalable web application for training and testing video understanding models for temporal action segmentation.

## Overview

MSBATN combines Temporal Convolutional Networks (TCN) and Transformer architectures to segment videos into actions with precise boundary detection. This project provides a user-friendly web interface for:

- **Training** video action segmentation models
- **Testing** and evaluating trained models
- **Visualizing** segmentation results and performance metrics
- **Comparing** multiple models (easily extensible)

## Features

- 🎯 **MSBATN Architecture**: TCN + Transformer for action boundary detection
- 🚀 **Scalable Model Registry**: Easily add and compare new models
- 🖥️ **Streamlit Web Interface**: Interactive training and testing
- 📊 **Rich Visualizations**: Performance metrics, confusion matrices, temporal plots
- 💾 **Checkpoint Management**: Save and resume training
- 📈 **TensorBoard Integration**: Real-time training monitoring

## Architecture

```
MSBATN Pipeline:
Input Video → Feature Extraction → TCN Stages → Transformer → Action Segmentation
                                      ↓
                              Boundary Detection
```

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd msbatn

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Launch Web Interface

```bash
streamlit run app.py
```

### 2. Prepare Your Data

Place your video dataset in the following structure:

```
data/
├── dataset_name/
│   ├── features/        # Pre-extracted video features
│   ├── groundTruth/     # Ground truth annotations
│   └── mapping.txt      # Action class mapping
```

### 3. Train a Model

- Navigate to the **Training** page
- Select dataset and configure hyperparameters
- Click "Start Training"
- Monitor progress in real-time

### 4. Test a Model

- Navigate to the **Testing** page
- Select a trained model checkpoint
- Upload test videos or select from dataset
- View segmentation results and metrics

## Project Structure

```
msbatn/
├── models/              # Model architectures
│   ├── msbatn.py       # Main MSBATN implementation
│   ├── tcn.py          # Temporal Convolutional Network
│   ├── transformer.py  # Transformer components
│   └── registry.py     # Model registry for extensibility
├── data/               # Data loaders and utilities
│   ├── dataset.py      # Video dataset loader
│   └── transforms.py   # Data augmentation
├── training/           # Training pipeline
│   ├── trainer.py      # Main trainer class
│   └── losses.py       # Loss functions
├── evaluation/         # Evaluation metrics
│   ├── metrics.py      # Segmentation metrics
│   └── visualize.py    # Visualization utilities
├── configs/            # Configuration files
│   └── default.yaml    # Default configuration
├── utils/              # Utility functions
│   ├── checkpoint.py   # Checkpoint management
│   └── logger.py       # Logging utilities
├── web/                # Streamlit web interface
│   ├── pages/          # Multi-page app
│   │   ├── 1_Training.py
│   │   ├── 2_Testing.py
│   │   └── 3_Model_Comparison.py
│   └── components/     # Reusable UI components
├── app.py              # Main Streamlit app
└── requirements.txt
```

## Adding New Models

To add a new model for comparison:

1. Implement your model in `models/your_model.py`
2. Register it in `models/registry.py`:

```python
from models.registry import register_model

@register_model('your_model_name')
class YourModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Your implementation
```

3. The model will automatically appear in the web interface!

## Supported Datasets

- Breakfast
- 50Salads
- GTEA
- Custom datasets (following the structure above)

## Citation

If you use this code, please cite:

```bibtex
@article{msbatn,
  title={Multi-Staged Boundary Aware Transformer Network for Temporal Action Segmentation},
  author={Your Name},
  journal={arXiv preprint},
  year={2024}
}
```

## License

MIT License
