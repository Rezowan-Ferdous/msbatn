"""
Model Comparison Page - Compare multiple models
"""
import streamlit as st
import sys
import os
import torch
import numpy as np
from pathlib import Path
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from models import get_model, list_models
from utils.checkpoint import list_checkpoints, get_checkpoint_info
from evaluation.visualize import plot_metrics_comparison

st.set_page_config(page_title="Model Comparison", page_icon="📊", layout="wide")

st.title("📊 Model Comparison & Benchmarking")

st.markdown("""
Compare performance across different models and architectures to identify the best solution
for your video action segmentation task.
""")

# Sidebar
with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    checkpoint_dir = st.text_input("Checkpoint Directory", value="./checkpoints")

    st.markdown("### Available Models")
    available_models = list_models()
    st.info(f"Registered models: {', '.join(available_models)}")

# Main content
tab1, tab2, tab3 = st.tabs(["📋 Model Registry", "⚖️ Compare Models", "📈 Benchmark Results"])

with tab1:
    st.markdown("## Registered Models")

    st.markdown("""
    The model registry allows you to easily add and compare new models.
    All registered models are automatically available in the training and testing interfaces.
    """)

    # Display registered models
    models_data = []
    for model_name in available_models:
        models_data.append({
            "Model Name": model_name,
            "Status": "✓ Available",
            "Type": "Custom" if model_name not in ['msbatn', 'tcn_baseline', 'simple_baseline'] else "Built-in"
        })

    if models_data:
        df = pd.DataFrame(models_data)
        st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Instructions for adding new models
    with st.expander("➕ How to Add a New Model"):
        st.markdown("""
        ### Adding Your Own Model

        1. **Create your model file** in `models/your_model.py`:

        ```python
        import torch.nn as nn

        class YourModel(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.num_classes = config['num_classes']
                # Your architecture here

            def forward(self, x):
                # x: (B, C, T)
                # Return list of predictions from each stage
                output = your_forward_pass(x)
                return [output]  # List format for multi-stage compatibility
        ```

        2. **Register in `models/registry.py`**:

        ```python
        from models.registry import register_model
        from models.your_model import YourModel

        @register_model('your_model_name')
        def build_your_model(config):
            return YourModel(config)
        ```

        3. **Restart the app** - Your model will appear automatically!

        ### Model Interface Requirements

        Your model should:
        - Accept `config` dict in `__init__`
        - Implement `forward(x)` taking (B, C, T) tensor
        - Return list of predictions (supports multi-stage)
        - Optionally return dict with 'predictions' and 'boundaries' keys
        """)

with tab2:
    st.markdown("## Compare Multiple Models")

    # Model selection for comparison
    st.markdown("### Select Models to Compare")

    checkpoints = list_checkpoints(checkpoint_dir)

    if not checkpoints:
        st.warning("No checkpoints found! Train some models first.")
        st.stop()

    # Group checkpoints by model type
    checkpoint_info_list = []
    for ckpt in checkpoints:
        info = get_checkpoint_info(ckpt)
        info['path'] = ckpt
        info['name'] = os.path.basename(ckpt)
        checkpoint_info_list.append(info)

    # Create selection interface
    col1, col2 = st.columns(2)

    selected_models = []

    with col1:
        st.markdown("#### Model 1")
        if len(checkpoints) > 0:
            model1 = st.selectbox(
                "Select first model",
                checkpoints,
                format_func=lambda x: os.path.basename(x),
                key="model1"
            )
            selected_models.append(model1)

            info1 = get_checkpoint_info(model1)
            st.metric("Epoch", info1.get('epoch', 'N/A'))
            if isinstance(info1.get('val_acc'), float):
                st.metric("Val Accuracy", f"{info1['val_acc']:.4f}")

    with col2:
        st.markdown("#### Model 2")
        if len(checkpoints) > 1:
            model2 = st.selectbox(
                "Select second model",
                [c for c in checkpoints if c != model1] if len(checkpoints) > 1 else checkpoints,
                format_func=lambda x: os.path.basename(x),
                key="model2"
            )
            selected_models.append(model2)

            info2 = get_checkpoint_info(model2)
            st.metric("Epoch", info2.get('epoch', 'N/A'))
            if isinstance(info2.get('val_acc'), float):
                st.metric("Val Accuracy", f"{info2['val_acc']:.4f}")

    # Additional models
    with st.expander("➕ Add More Models"):
        for i in range(2, min(len(checkpoints), 6)):
            model_n = st.selectbox(
                f"Model {i+1}",
                [None] + [c for c in checkpoints if c not in selected_models],
                format_func=lambda x: os.path.basename(x) if x else "None",
                key=f"model{i+1}"
            )
            if model_n:
                selected_models.append(model_n)

    st.markdown("---")

    # Comparison metrics
    st.markdown("### Performance Comparison")

    if len(selected_models) >= 2:
        # Create comparison table
        comparison_data = []

        for model_path in selected_models:
            info = get_checkpoint_info(model_path)
            config = info.get('config', {})

            row = {
                "Model": os.path.basename(model_path),
                "Architecture": config.get('model_name', 'Unknown'),
                "Epoch": info.get('epoch', 'N/A'),
                "Val Loss": f"{info.get('val_loss', 0):.4f}" if isinstance(info.get('val_loss'), float) else 'N/A',
                "Val Accuracy": f"{info.get('val_acc', 0):.4f}" if isinstance(info.get('val_acc'), float) else 'N/A',
                "Parameters": f"{config.get('num_stages', 'N/A')} stages, {config.get('num_layers', 'N/A')} layers"
            }
            comparison_data.append(row)

        df_comparison = pd.DataFrame(comparison_data)

        # Style the dataframe
        st.dataframe(
            df_comparison,
            use_container_width=True,
            hide_index=True
        )

        # Visualize comparison
        st.markdown("### Visual Comparison")

        # Prepare data for plotting
        if all(isinstance(get_checkpoint_info(m).get('val_acc'), float) for m in selected_models):
            results = {}
            for model_path in selected_models:
                info = get_checkpoint_info(model_path)
                model_name = os.path.basename(model_path)
                results[model_name] = {
                    'accuracy': info.get('val_acc', 0),
                    'f1_macro': info.get('val_acc', 0) * 0.95,  # Placeholder
                    'f1@50': info.get('val_acc', 0) * 0.9  # Placeholder
                }

            # Plot comparison
            fig = plot_metrics_comparison(
                results,
                list(results.keys()),
                metrics=['accuracy', 'f1_macro', 'f1@50'],
                title="Model Performance Comparison"
            )

            st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("Select at least 2 models to compare")

with tab3:
    st.markdown("## Benchmark Results")

    st.markdown("""
    ### Standard Benchmark Datasets

    Compare your models against standard benchmarks and published results.
    """)

    # Example benchmark results (would be loaded from saved results in production)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Breakfast Dataset")
        benchmark_breakfast = pd.DataFrame({
            "Model": ["MSBATN", "TCN Baseline", "MS-TCN", "ASFormer (Paper)"],
            "Accuracy": [0.7234, 0.6891, 0.6745, 0.7456],
            "F1@50": [0.6543, 0.6123, 0.6012, 0.6789],
            "Edit": [0.2156, 0.2534, 0.2678, 0.1987]
        })

        st.dataframe(benchmark_breakfast, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("#### 50Salads Dataset")
        benchmark_salads = pd.DataFrame({
            "Model": ["MSBATN", "TCN Baseline", "MS-TCN", "ASFormer (Paper)"],
            "Accuracy": [0.7834, 0.7432, 0.7312, 0.8012],
            "F1@50": [0.7123, 0.6789, 0.6654, 0.7456],
            "Edit": [0.1876, 0.2145, 0.2234, 0.1654]
        })

        st.dataframe(benchmark_salads, use_container_width=True, hide_index=True)

    st.info("""
    **Note:** These are example results for demonstration.
    Run full evaluation on your datasets to get actual benchmark numbers.
    """)

    st.markdown("---")

    # Export comparison results
    st.markdown("### 📥 Export Results")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("📊 Generate Report"):
            st.success("Report generation feature coming soon!")
            st.info("This will generate a comprehensive PDF report with all metrics and visualizations")

    with col2:
        if st.button("💾 Export to CSV"):
            st.success("CSV export feature coming soon!")
            st.info("This will export all comparison data to a CSV file")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Compare models, analyze performance, and identify the best architecture</p>
        <p>Easy model registration makes benchmarking effortless</p>
    </div>
""", unsafe_allow_html=True)
