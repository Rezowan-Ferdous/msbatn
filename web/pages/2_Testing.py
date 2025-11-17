"""
Testing Page - Evaluate trained models
"""
import streamlit as st
import sys
import os
import torch
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from models import get_model
from utils.checkpoint import list_checkpoints, load_checkpoint, get_checkpoint_info
from evaluation.metrics import compute_metrics
from evaluation.visualize import plot_segmentation, plot_confusion_matrix

st.set_page_config(page_title="Testing", page_icon="🧪", layout="wide")

st.title("🧪 Model Testing & Evaluation")

# Sidebar - Model Selection
with st.sidebar:
    st.markdown("## 🎯 Model Selection")

    checkpoint_dir = st.text_input("Checkpoint Directory", value="./checkpoints")

    checkpoints = list_checkpoints(checkpoint_dir)

    if checkpoints:
        selected_checkpoint = st.selectbox(
            "Select Model Checkpoint",
            checkpoints,
            format_func=lambda x: os.path.basename(x)
        )

        # Show checkpoint info
        if selected_checkpoint:
            info = get_checkpoint_info(selected_checkpoint)
            st.markdown("### Checkpoint Info")
            st.metric("Epoch", info.get('epoch', 'N/A'))

            val_acc = info.get('val_acc', 'N/A')
            if isinstance(val_acc, float):
                st.metric("Val Accuracy", f"{val_acc:.4f}")
            else:
                st.metric("Val Accuracy", val_acc)

            st.text(f"Size: {info.get('file_size_mb', 0):.2f} MB")

    else:
        st.warning("No checkpoints found!")
        selected_checkpoint = None

    st.markdown("---")

    # Dataset selection
    st.markdown("## 📊 Test Dataset")

    dataset_path = st.text_input(
        "Dataset Path",
        value="./data/breakfast",
        help="Path to dataset directory"
    )

    test_split = st.text_input(
        "Test Split File",
        value="",
        help="Path to test split file (leave empty to use all)"
    )

    st.markdown("---")

    # Device selection
    device = st.radio(
        "Device",
        ["cuda" if torch.cuda.is_available() else "cpu", "cpu"],
        index=0
    )

# Main content
if selected_checkpoint is None:
    st.warning("⚠️ Please select a model checkpoint from the sidebar to begin testing.")
    st.stop()

# Load model
@st.cache_resource
def load_model(checkpoint_path, device):
    """Load model from checkpoint"""
    try:
        checkpoint = load_checkpoint(checkpoint_path, torch.device(device))
        config = checkpoint['config']

        # Build model
        model = get_model(config['model_name'], config)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        model.to(device)

        return model, config
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

model, config = load_model(selected_checkpoint, device)

if model is None:
    st.error("Failed to load model!")
    st.stop()

st.success(f"✓ Model loaded successfully: {config.get('model_name', 'Unknown')}")

# Tabs for different testing modes
tab1, tab2, tab3 = st.tabs(["📹 Single Video Test", "📊 Dataset Evaluation", "📈 Performance Analysis"])

with tab1:
    st.markdown("## Single Video Inference")

    # Check if dataset exists
    if os.path.exists(dataset_path):
        features_path = os.path.join(dataset_path, 'features')
        gt_path = os.path.join(dataset_path, 'groundTruth')

        if os.path.exists(features_path):
            # List available videos
            video_files = [f.replace('.npy', '') for f in os.listdir(features_path) if f.endswith('.npy')]

            if video_files:
                selected_video = st.selectbox("Select Video", video_files)

                if st.button("🔍 Run Inference", type="primary"):
                    # Load features
                    feature_file = os.path.join(features_path, f"{selected_video}.npy")
                    features = np.load(feature_file)

                    # Load ground truth
                    gt_file = os.path.join(gt_path, f"{selected_video}.txt")
                    if os.path.exists(gt_file):
                        with open(gt_file, 'r') as f:
                            gt_labels_str = [line.strip() for line in f]

                        # Load mapping
                        mapping_file = os.path.join(dataset_path, 'mapping.txt')
                        if os.path.exists(mapping_file):
                            actions_dict = {}
                            with open(mapping_file, 'r') as f:
                                for line in f:
                                    if line.strip():
                                        action_id, action_name = line.strip().split()
                                        actions_dict[action_name] = int(action_id)

                            # Convert labels to indices
                            gt_labels = np.array([actions_dict.get(a, 0) for a in gt_labels_str])

                            # Reverse mapping for visualization
                            idx_to_action = {v: k for k, v in actions_dict.items()}
                        else:
                            gt_labels = np.zeros(len(features), dtype=np.int64)
                            idx_to_action = None
                    else:
                        gt_labels = None
                        idx_to_action = None

                    # Prepare input
                    features_tensor = torch.from_numpy(features).float().unsqueeze(0).transpose(1, 2)  # (1, C, T)
                    features_tensor = features_tensor.to(device)

                    # Run inference
                    with torch.no_grad():
                        with st.spinner("Running inference..."):
                            if hasattr(model, 'predict'):
                                predictions, boundaries = model.predict(features_tensor)
                            else:
                                outputs = model(features_tensor, return_boundary=True)
                                if isinstance(outputs, dict):
                                    predictions = outputs['predictions'][-1]
                                    boundaries = outputs.get('boundaries', None)
                                else:
                                    predictions = outputs[-1]
                                    boundaries = None

                    # Get predicted labels
                    pred_labels = torch.argmax(predictions, dim=1).squeeze().cpu().numpy()

                    # Display results
                    st.success("✓ Inference completed!")

                    # Metrics
                    if gt_labels is not None:
                        st.markdown("### 📊 Metrics")

                        col1, col2, col3, col4 = st.columns(4)

                        metrics = compute_metrics(
                            pred_labels.tolist(),
                            gt_labels.tolist(),
                            config['num_classes']
                        )

                        with col1:
                            st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
                        with col2:
                            st.metric("F1 (Macro)", f"{metrics['f1_macro']:.4f}")
                        with col3:
                            st.metric("F1@50", f"{metrics['f1@50']:.4f}")
                        with col4:
                            st.metric("Edit Distance", f"{metrics['edit_distance']:.4f}")

                    # Visualization
                    st.markdown("### 🎬 Segmentation Visualization")

                    if gt_labels is not None:
                        # Prepare boundaries for visualization
                        if boundaries is not None:
                            boundaries_np = boundaries.squeeze().cpu().numpy()
                        else:
                            boundaries_np = None

                        # Plot
                        fig = plot_segmentation(
                            pred_labels,
                            gt_labels,
                            boundaries_np,
                            class_names=[idx_to_action.get(i, f"Class {i}") for i in range(config['num_classes'])] if idx_to_action else None,
                            title=f"Segmentation Results - {selected_video}"
                        )

                        st.plotly_chart(fig, use_container_width=True)

                    # Download predictions
                    st.markdown("### 💾 Export Results")

                    col1, col2 = st.columns(2)

                    with col1:
                        # Save predictions as text
                        if idx_to_action:
                            pred_text = '\n'.join([idx_to_action.get(int(p), f"class_{int(p)}") for p in pred_labels])
                        else:
                            pred_text = '\n'.join([str(int(p)) for p in pred_labels])

                        st.download_button(
                            label="📥 Download Predictions (.txt)",
                            data=pred_text,
                            file_name=f"{selected_video}_predictions.txt",
                            mime="text/plain"
                        )

                    with col2:
                        # Save predictions as numpy
                        import io
                        buffer = io.BytesIO()
                        np.save(buffer, pred_labels)
                        buffer.seek(0)

                        st.download_button(
                            label="📥 Download Predictions (.npy)",
                            data=buffer,
                            file_name=f"{selected_video}_predictions.npy",
                            mime="application/octet-stream"
                        )

            else:
                st.warning("No video files found in features directory")
        else:
            st.error(f"Features directory not found: {features_path}")
    else:
        st.error(f"Dataset path does not exist: {dataset_path}")

with tab2:
    st.markdown("## Dataset Evaluation")

    st.info("""
    Evaluate the model on the entire test dataset to get comprehensive metrics.

    This will process all videos in the test split and compute:
    - Overall accuracy
    - Per-class F1 scores
    - Segment-level metrics (F1@10, F1@25, F1@50)
    - Edit distance
    - Confusion matrix
    """)

    if st.button("🚀 Run Full Evaluation", type="primary"):
        st.warning("Full evaluation is compute-intensive. This is a placeholder for the demo.")

        # In production, this would:
        # 1. Load test dataloader
        # 2. Run inference on all videos
        # 3. Compute comprehensive metrics
        # 4. Generate visualizations

        st.info("""
        For full dataset evaluation, please run:
        ```bash
        python evaluate.py --checkpoint {checkpoint_path} --dataset {dataset_path} --split test
        ```
        """)

        # Placeholder results
        st.markdown("### Results (Example)")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accuracy", "0.7234")
        with col2:
            st.metric("F1 (Macro)", "0.6891")
        with col3:
            st.metric("F1@50", "0.6543")
        with col4:
            st.metric("Edit Distance", "0.2156")

with tab3:
    st.markdown("## Performance Analysis")

    st.markdown("""
    ### 📈 Detailed Performance Metrics

    This section provides in-depth analysis of model performance including:
    - Per-class accuracies
    - Confusion matrix
    - Temporal analysis
    - Boundary detection performance
    """)

    # Placeholder visualizations
    st.info("Run inference or evaluation to view detailed performance analysis")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Select a checkpoint and test video to run inference</p>
        <p>Visualize results and export predictions</p>
    </div>
""", unsafe_allow_html=True)
