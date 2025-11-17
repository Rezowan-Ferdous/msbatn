# MSBATN Quick Start Guide

Get started with training and testing video action segmentation models in minutes!

## Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd msbatn

# Install dependencies
pip install -r requirements.txt
```

## Quick Start with Web Interface

The easiest way to get started is using the Streamlit web interface:

```bash
streamlit run app.py
```

This will launch the web application at `http://localhost:8501`.

### Using the Web Interface

1. **Training Page**: Configure and train models
   - Select model architecture (MSBATN, TCN Baseline, etc.)
   - Configure dataset path and splits
   - Set hyperparameters
   - Start training and monitor progress

2. **Testing Page**: Evaluate trained models
   - Load a trained checkpoint
   - Run inference on test videos
   - Visualize segmentation results
   - Export predictions

3. **Model Comparison**: Compare multiple models
   - View all registered models
   - Compare performance metrics
   - Benchmark against baselines

## Command-Line Training

For more control, use the command-line interface:

```bash
# Train with default configuration
python train.py --config configs/default.yaml

# Train with custom dataset
python train.py --config configs/default.yaml --dataset ./data/your_dataset

# Resume from checkpoint
python train.py --config configs/default.yaml --resume ./checkpoints/latest.pth

# Override specific parameters
python train.py --config configs/default.yaml --epochs 100 --batch_size 16 --lr 0.001
```

## Command-Line Evaluation

```bash
# Evaluate on test set
python evaluate.py --checkpoint ./checkpoints/best.pth --dataset ./data/breakfast --split ./data/breakfast/splits/test.split1.bundle

# Save predictions
python evaluate.py --checkpoint ./checkpoints/best.pth --dataset ./data/breakfast --save_predictions --output_dir ./outputs
```

## Data Preparation

### Dataset Structure

Your dataset should follow this structure:

```
data/
└── your_dataset/
    ├── features/           # Pre-extracted video features (.npy)
    │   ├── video1.npy     # Shape: (T, C) e.g., (1000, 2048)
    │   ├── video2.npy
    │   └── ...
    ├── groundTruth/        # Ground truth labels (.txt)
    │   ├── video1.txt     # One action label per line
    │   ├── video2.txt
    │   └── ...
    ├── mapping.txt         # Action ID to name mapping
    └── splits/             # Optional train/val/test splits
        ├── train.split1.bundle
        └── test.split1.bundle
```

### Feature Extraction

Extract features from your videos using a pre-trained video model:

```python
# Example using I3D features (pseudo-code)
import torch
from your_feature_extractor import I3D

model = I3D(pretrained=True)
features = model.extract_features('path/to/video.mp4')
np.save('features/video1.npy', features)  # Shape: (num_frames, 2048)
```

### Ground Truth Format

Each `.txt` file contains one action label per frame:

```
background
background
take_bowl
take_bowl
pour_milk
pour_milk
stir_coffee
...
```

### Mapping File

`mapping.txt` maps action names to integer IDs:

```
0 background
1 take_bowl
2 pour_milk
3 stir_coffee
4 pour_coffee
...
```

## Example Configurations

### MSBATN (Full Model)

```yaml
model:
  name: 'msbatn'
  num_classes: 10
  num_stages: 4
  num_layers: 10
  num_f_maps: 64
  transformer_layers: 4
  transformer_heads: 8
  use_boundary_loss: true

training:
  num_epochs: 50
  batch_size: 8
  learning_rate: 0.0005
```

### TCN Baseline

```yaml
model:
  name: 'tcn_baseline'
  num_classes: 10
  num_stages: 4
  num_layers: 10
  num_f_maps: 64

training:
  num_epochs: 50
  batch_size: 8
  learning_rate: 0.0005
```

## Adding Your Own Model

1. Create `models/your_model.py`:

```python
import torch.nn as nn

class YourModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_classes = config['num_classes']
        # Your architecture

    def forward(self, x):
        # x: (B, C, T)
        output = self.your_forward(x)
        return [output]  # List for multi-stage compatibility
```

2. Register in `models/registry.py`:

```python
from models.registry import register_model
from models.your_model import YourModel

@register_model('your_model')
def build_your_model(config):
    return YourModel(config)
```

3. Use it!

```bash
python train.py --config your_config.yaml
```

Your model will automatically appear in the web interface!

## Monitoring Training

### TensorBoard

Training automatically logs to TensorBoard:

```bash
tensorboard --logdir=./logs
```

Open `http://localhost:6006` to view:
- Training/validation loss curves
- Learning rate schedule
- Per-stage losses
- Boundary detection loss

## Tips & Best Practices

### Performance Optimization

1. **Use GPU**: Training on GPU is 10-50x faster
   ```bash
   python train.py --device cuda
   ```

2. **Batch Size**: Larger batch sizes are faster but require more memory
   - Start with 8, increase to 16 or 32 if memory allows

3. **Temporal Sampling**: Downsample long videos
   ```yaml
   training:
     sample_rate: 2  # Use every 2nd frame
   ```

4. **Multi-GPU**: Use DataParallel for multiple GPUs
   ```python
   model = nn.DataParallel(model)
   ```

### Model Selection

- **MSBATN**: Best accuracy, captures long-range dependencies
- **TCN Baseline**: Fast training, good for quick experiments
- **Simple Baseline**: Debugging and sanity checks

### Hyperparameter Tuning

Key parameters to tune:
- `learning_rate`: 0.0001 - 0.001
- `num_stages`: 3-5 (more stages = better but slower)
- `num_layers`: 8-12 per stage
- `transformer_layers`: 3-6
- `dropout`: 0.3-0.7

## Troubleshooting

### Out of Memory

- Reduce `batch_size`
- Increase `sample_rate`
- Reduce `num_f_maps` or `transformer_dim`

### Poor Performance

- Check data preprocessing
- Verify ground truth labels
- Increase model capacity
- Train for more epochs
- Try different learning rates

### Slow Training

- Use GPU (`--device cuda`)
- Increase `batch_size`
- Reduce `num_workers` if CPU bottleneck
- Use temporal sampling

## Next Steps

1. **Prepare your dataset** following the structure above
2. **Train a baseline** to verify everything works
3. **Train MSBATN** for best performance
4. **Compare models** using the comparison page
5. **Add your own models** to experiment with new architectures

## Resources

- Full documentation: `README.md`
- Model architectures: `models/`
- Example configs: `configs/`
- Web interface: `app.py` and `web/pages/`

Happy training! 🚀
