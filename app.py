"""
MSBATN Web Application - Main Entry Point
Streamlit app for training and testing video action segmentation models
"""
import streamlit as st
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

# Page configuration
st.set_page_config(
    page_title="MSBATN - Video Action Segmentation",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        padding-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
    }
    </style>
""", unsafe_allow_html=True)

# Main page content
st.markdown('<div class="main-header">🎬 MSBATN</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Multi-Staged Boundary Aware Transformer Network for Video Action Segmentation</div>',
    unsafe_allow_html=True
)

# Introduction
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 🚀 Training")
    st.write("Train new models or continue from checkpoints")
    st.info("""
    - Configure model architecture
    - Select dataset and splits
    - Monitor training progress
    - Manage checkpoints
    """)

with col2:
    st.markdown("### 🧪 Testing")
    st.write("Evaluate trained models on test data")
    st.info("""
    - Load trained models
    - Run inference on videos
    - View segmentation results
    - Analyze performance metrics
    """)

with col3:
    st.markdown("### 📊 Model Comparison")
    st.write("Compare performance across models")
    st.info("""
    - Benchmark multiple models
    - Visualize metrics
    - Generate reports
    - Export results
    """)

st.markdown("---")

# Architecture overview
st.markdown("## 🏗️ Architecture Overview")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    ### MSBATN Pipeline

    The Multi-Staged Boundary Aware Transformer Network combines:

    1. **Multi-Stage TCN**: Temporal Convolutional Network with dilated convolutions for multi-scale temporal modeling
    2. **Boundary Detection**: Dedicated head for detecting action boundaries
    3. **Transformer**: Captures long-range temporal dependencies
    4. **Boundary-Aware Attention**: Focuses on action transitions

    **Key Features:**
    - Multi-stage refinement for accurate segmentation
    - Explicit boundary modeling
    - Scalable architecture for easy model comparison
    - Support for multiple datasets (Breakfast, 50Salads, GTEA, etc.)
    """)

with col2:
    st.markdown("""
    ### Supported Models

    - **MSBATN** (Full model)
    - **TCN Baseline** (TCN only)
    - **Simple Baseline**
    - *Add your own models!*

    ### Datasets

    - Breakfast
    - 50Salads
    - GTEA
    - Custom datasets
    """)

st.markdown("---")

# Quick start guide
st.markdown("## 🎯 Quick Start")

with st.expander("📝 How to prepare your dataset"):
    st.markdown("""
    ### Dataset Structure

    Organize your dataset in the following structure:

    ```
    data/
    └── dataset_name/
        ├── features/           # Pre-extracted video features (.npy)
        │   ├── video1.npy
        │   ├── video2.npy
        │   └── ...
        ├── groundTruth/        # Ground truth labels (.txt)
        │   ├── video1.txt
        │   ├── video2.txt
        │   └── ...
        ├── mapping.txt         # Action class mapping
        └── splits/             # Train/val/test splits (optional)
            ├── train.split1.bundle
            ├── test.split1.bundle
            └── ...
    ```

    ### Feature Extraction

    Features should be pre-extracted using:
    - **I3D** (Inflated 3D ConvNet)
    - **ResNet** (2D features)
    - **SlowFast**
    - Or any other video feature extractor

    Each `.npy` file should have shape `(T, C)` where:
    - `T` = number of frames
    - `C` = feature dimension (e.g., 2048)

    ### Ground Truth Format

    Each line in the `.txt` file contains the action label for that frame:
    ```
    action_1
    action_1
    action_2
    action_2
    ...
    ```

    ### Mapping File

    `mapping.txt` maps action names to integer IDs:
    ```
    0 background
    1 take_bowl
    2 pour_milk
    3 stir_coffee
    ...
    ```
    """)

with st.expander("🔧 Adding New Models"):
    st.markdown("""
    ### How to Add Your Own Model

    1. **Create your model** in `models/your_model.py`:

    ```python
    import torch.nn as nn

    class YourModel(nn.Module):
        def __init__(self, config):
            super().__init__()
            # Your architecture here

        def forward(self, x):
            # Returns list of predictions from each stage
            return [output]
    ```

    2. **Register your model** in `models/registry.py`:

    ```python
    from models.registry import register_model

    @register_model('your_model')
    def build_your_model(config):
        return YourModel(config)
    ```

    3. **That's it!** Your model will automatically appear in the web interface.
    """)

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Built with ❤️ using PyTorch and Streamlit</p>
        <p>Navigate using the sidebar to get started →</p>
    </div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("## 📚 Navigation")
    st.info("""
    Use the pages above to:
    1. Train models
    2. Test models
    3. Compare results
    """)

    st.markdown("## 📖 Resources")
    st.markdown("""
    - [Documentation](README.md)
    - [GitHub Repository](#)
    - [Paper](#)
    """)

    st.markdown("## ⚙️ System Info")
    import torch
    st.text(f"PyTorch: {torch.__version__}")
    st.text(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        st.text(f"CUDA Device: {torch.cuda.get_device_name(0)}")
