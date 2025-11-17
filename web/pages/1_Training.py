"""
Training Page - Configure and train models
"""
import streamlit as st
import sys
import os
import torch
import yaml
from pathlib import Path
import threading
import time

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from models import get_model, list_models
from data import create_dataloaders
from training import Trainer
from utils.config import load_config, save_config
from utils.checkpoint import list_checkpoints, get_checkpoint_info

st.set_page_config(page_title="Training", page_icon="🚀", layout="wide")

st.title("🚀 Model Training")

# Initialize session state
if 'training_active' not in st.session_state:
    st.session_state.training_active = False
if 'training_logs' not in st.session_state:
    st.session_state.training_logs = []

# Sidebar - Configuration
with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    # Model selection
    st.markdown("### Model")
    available_models = list_models()
    selected_model = st.selectbox(
        "Select Model Architecture",
        available_models,
        index=0 if 'msbatn' in available_models else 0
    )

    # Dataset configuration
    st.markdown("### Dataset")
    dataset_path = st.text_input(
        "Dataset Path",
        value="./data/breakfast",
        help="Path to dataset directory"
    )

    train_split = st.text_input(
        "Train Split File",
        value="",
        help="Path to train split file (leave empty to use all)"
    )

    val_split = st.text_input(
        "Validation Split File",
        value="",
        help="Path to validation split file"
    )

    # Training parameters
    st.markdown("### Training Parameters")

    num_epochs = st.number_input("Number of Epochs", min_value=1, max_value=200, value=50)
    batch_size = st.number_input("Batch Size", min_value=1, max_value=32, value=8)
    learning_rate = st.number_input(
        "Learning Rate",
        min_value=0.00001,
        max_value=0.01,
        value=0.0005,
        format="%.5f"
    )

    # Advanced options
    with st.expander("Advanced Options"):
        num_workers = st.number_input("Num Workers", min_value=0, max_value=16, value=4)
        sample_rate = st.number_input("Temporal Sample Rate", min_value=1, max_value=10, value=1)
        weight_decay = st.number_input("Weight Decay", min_value=0.0, max_value=0.01, value=0.0001, format="%.5f")

        # Model-specific parameters
        if selected_model == 'msbatn':
            st.markdown("#### MSBATN Parameters")
            num_stages = st.number_input("Number of Stages", min_value=1, max_value=8, value=4)
            num_layers = st.number_input("TCN Layers per Stage", min_value=1, max_value=15, value=10)
            num_f_maps = st.number_input("Feature Maps", min_value=32, max_value=256, value=64)
            transformer_layers = st.number_input("Transformer Layers", min_value=1, max_value=12, value=4)
            transformer_heads = st.number_input("Transformer Heads", min_value=1, max_value=16, value=8)
        else:
            num_stages = 4
            num_layers = 10
            num_f_maps = 64
            transformer_layers = 4
            transformer_heads = 8

    # Checkpoint options
    st.markdown("### Checkpoints")
    checkpoint_dir = st.text_input("Checkpoint Directory", value="./checkpoints")

    resume_training = st.checkbox("Resume from Checkpoint")
    if resume_training:
        checkpoints = list_checkpoints(checkpoint_dir)
        if checkpoints:
            selected_checkpoint = st.selectbox("Select Checkpoint", checkpoints)
        else:
            st.warning("No checkpoints found!")
            selected_checkpoint = None

# Main content
tab1, tab2, tab3 = st.tabs(["📋 Configuration", "📊 Training Progress", "💾 Checkpoints"])

with tab1:
    st.markdown("## Training Configuration Summary")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Model Configuration")
        st.json({
            "model": selected_model,
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay
        })

    with col2:
        st.markdown("### Dataset Configuration")
        st.json({
            "dataset_path": dataset_path,
            "train_split": train_split if train_split else "All files",
            "val_split": val_split if val_split else "Not specified",
            "sample_rate": sample_rate,
            "num_workers": num_workers
        })

    # Dataset validation
    st.markdown("### Dataset Validation")
    if os.path.exists(dataset_path):
        features_path = os.path.join(dataset_path, 'features')
        gt_path = os.path.join(dataset_path, 'groundTruth')
        mapping_path = os.path.join(dataset_path, 'mapping.txt')

        col1, col2, col3 = st.columns(3)

        with col1:
            if os.path.exists(features_path):
                num_features = len([f for f in os.listdir(features_path) if f.endswith('.npy')])
                st.success(f"✓ Features: {num_features} files")
            else:
                st.error("✗ Features directory not found")

        with col2:
            if os.path.exists(gt_path):
                num_gt = len([f for f in os.listdir(gt_path) if f.endswith('.txt')])
                st.success(f"✓ Ground Truth: {num_gt} files")
            else:
                st.error("✗ Ground Truth directory not found")

        with col3:
            if os.path.exists(mapping_path):
                with open(mapping_path, 'r') as f:
                    num_classes = len(f.readlines())
                st.success(f"✓ Classes: {num_classes}")
            else:
                st.error("✗ Mapping file not found")
                num_classes = 10  # Default

    else:
        st.error(f"Dataset path does not exist: {dataset_path}")
        num_classes = 10

    # Start training button
    st.markdown("---")

    col1, col2, col3 = st.columns([1, 1, 1])

    with col2:
        if not st.session_state.training_active:
            if st.button("🚀 Start Training", type="primary", use_container_width=True):
                # Build configuration
                config = {
                    'model_name': selected_model,
                    'num_classes': num_classes,
                    'num_stages': num_stages,
                    'num_layers': num_layers,
                    'num_f_maps': num_f_maps,
                    'input_dim': 2048,  # Assuming I3D features
                    'transformer_heads': transformer_heads,
                    'transformer_layers': transformer_layers,
                    'transformer_dim': 256,
                    'transformer_feedforward': 1024,
                    'dropout': 0.5,
                    'use_boundary_loss': True,
                    'learning_rate': learning_rate,
                    'weight_decay': weight_decay,
                    'tmse_weight': 0.15,
                    'boundary_weight': 1.0
                }

                # Save configuration
                os.makedirs(checkpoint_dir, exist_ok=True)
                save_config(config, os.path.join(checkpoint_dir, 'config.yaml'))

                st.session_state.training_config = config
                st.session_state.training_params = {
                    'dataset_path': dataset_path,
                    'train_split': train_split if train_split else None,
                    'val_split': val_split if val_split else None,
                    'batch_size': batch_size,
                    'num_workers': num_workers,
                    'sample_rate': sample_rate,
                    'num_epochs': num_epochs,
                    'checkpoint_dir': checkpoint_dir
                }
                st.session_state.training_active = True
                st.rerun()
        else:
            if st.button("⏹️ Stop Training", type="secondary", use_container_width=True):
                st.session_state.training_active = False
                st.rerun()

with tab2:
    st.markdown("## Training Progress")

    if st.session_state.training_active:
        st.info("🔄 Training is in progress...")

        # Placeholder for training metrics
        progress_placeholder = st.empty()
        metrics_placeholder = st.empty()

        # Note: In a real implementation, you would run training in a separate thread
        # and update these placeholders periodically with actual training metrics
        with progress_placeholder.container():
            st.markdown("### Current Epoch")
            progress_bar = st.progress(0)
            st.text("Epoch 0/0 - Loss: 0.0000")

        with metrics_placeholder.container():
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Train Loss", "0.0000")
            with col2:
                st.metric("Val Loss", "0.0000")
            with col3:
                st.metric("Val Accuracy", "0.0%")
            with col4:
                st.metric("Best Acc", "0.0%")

        st.warning("""
        **Note:** This is a demo interface. In production, training would run in the background
        with real-time updates via WebSocket or polling.

        For actual training, please run:
        ```bash
        python train.py --config configs/default.yaml
        ```
        """)

    else:
        st.info("No training in progress. Configure training settings and click 'Start Training'.")

        # Show training logs directory
        st.markdown("### Training Logs")
        if os.path.exists("./logs"):
            st.success("TensorBoard logs available at: `./logs`")
            st.code("tensorboard --logdir=./logs", language="bash")

with tab3:
    st.markdown("## Saved Checkpoints")

    if os.path.exists(checkpoint_dir):
        checkpoints = list_checkpoints(checkpoint_dir)

        if checkpoints:
            st.success(f"Found {len(checkpoints)} checkpoint(s)")

            for ckpt_path in checkpoints:
                with st.expander(f"📦 {os.path.basename(ckpt_path)}"):
                    info = get_checkpoint_info(ckpt_path)

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric("Epoch", info.get('epoch', 'N/A'))
                    with col2:
                        val_loss = info.get('val_loss', 'N/A')
                        if isinstance(val_loss, float):
                            st.metric("Val Loss", f"{val_loss:.4f}")
                        else:
                            st.metric("Val Loss", val_loss)
                    with col3:
                        val_acc = info.get('val_acc', 'N/A')
                        if isinstance(val_acc, float):
                            st.metric("Val Accuracy", f"{val_acc:.4f}")
                        else:
                            st.metric("Val Accuracy", val_acc)

                    st.text(f"File Size: {info.get('file_size_mb', 0):.2f} MB")
                    st.text(f"Path: {ckpt_path}")

        else:
            st.info("No checkpoints found. Train a model to create checkpoints.")
    else:
        st.info(f"Checkpoint directory does not exist: {checkpoint_dir}")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Configure your model and dataset, then start training!</p>
        <p>Monitor progress in real-time and manage checkpoints</p>
    </div>
""", unsafe_allow_html=True)
