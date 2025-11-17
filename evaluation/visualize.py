"""
Visualization utilities for action segmentation results
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import List, Optional


def plot_segmentation(
    predictions: np.ndarray,
    targets: np.ndarray,
    boundaries: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
    title: str = "Action Segmentation"
):
    """
    Plot temporal action segmentation results using Plotly

    Args:
        predictions: (T,) predicted labels
        targets: (T,) ground truth labels
        boundaries: (T,) boundary probabilities (optional)
        class_names: List of action class names
        title: Plot title

    Returns:
        Plotly figure object
    """
    time_steps = np.arange(len(predictions))

    # Create subplots
    if boundaries is not None:
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=("Ground Truth", "Predictions", "Boundary Probabilities"),
            row_heights=[0.35, 0.35, 0.3],
            vertical_spacing=0.1
        )
    else:
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=("Ground Truth", "Predictions"),
            row_heights=[0.5, 0.5],
            vertical_spacing=0.1
        )

    # Color map for actions
    num_classes = max(max(predictions), max(targets)) + 1
    colors = plt.cm.tab20(np.linspace(0, 1, num_classes))
    color_map = {i: f'rgb({int(c[0]*255)},{int(c[1]*255)},{int(c[2]*255)})'
                 for i, c in enumerate(colors)}

    # Plot ground truth
    for label in np.unique(targets):
        mask = targets == label
        segments = get_continuous_segments(mask)

        for start, end in segments:
            label_name = class_names[label] if class_names else f"Action {label}"
            fig.add_trace(
                go.Scatter(
                    x=[start, end],
                    y=[label, label],
                    mode='lines',
                    line=dict(color=color_map[label], width=20),
                    name=label_name,
                    legendgroup=f"gt_{label}",
                    showlegend=(start == segments[0][0]),  # Only show legend for first segment
                    hovertemplate=f"{label_name}<br>Frames: {start}-{end}<extra></extra>"
                ),
                row=1, col=1
            )

    # Plot predictions
    for label in np.unique(predictions):
        mask = predictions == label
        segments = get_continuous_segments(mask)

        for start, end in segments:
            label_name = class_names[label] if class_names else f"Action {label}"
            fig.add_trace(
                go.Scatter(
                    x=[start, end],
                    y=[label, label],
                    mode='lines',
                    line=dict(color=color_map[label], width=20),
                    name=label_name,
                    legendgroup=f"pred_{label}",
                    showlegend=False,
                    hovertemplate=f"{label_name}<br>Frames: {start}-{end}<extra></extra>"
                ),
                row=2, col=1
            )

    # Plot boundaries if provided
    if boundaries is not None:
        fig.add_trace(
            go.Scatter(
                x=time_steps,
                y=boundaries,
                mode='lines',
                line=dict(color='red', width=2),
                name='Boundary Probability',
                hovertemplate='Frame: %{x}<br>Probability: %{y:.3f}<extra></extra>'
            ),
            row=3, col=1
        )

    # Update layout
    fig.update_xaxes(title_text="Frame", row=3 if boundaries is not None else 2, col=1)
    fig.update_yaxes(title_text="Action Class", row=1, col=1)
    fig.update_yaxes(title_text="Action Class", row=2, col=1)

    if boundaries is not None:
        fig.update_yaxes(title_text="Probability", row=3, col=1, range=[0, 1])

    fig.update_layout(
        title=title,
        height=800 if boundaries is not None else 600,
        hovermode='closest',
        showlegend=True
    )

    return fig


def get_continuous_segments(mask: np.ndarray):
    """
    Get continuous segments where mask is True

    Returns:
        List of (start, end) tuples
    """
    segments = []
    in_segment = False
    start = 0

    for i, val in enumerate(mask):
        if val and not in_segment:
            start = i
            in_segment = True
        elif not val and in_segment:
            segments.append((start, i))
            in_segment = False

    if in_segment:
        segments.append((start, len(mask)))

    return segments


def plot_confusion_matrix(
    predictions: List,
    targets: List,
    class_names: Optional[List[str]] = None,
    normalize: bool = True,
    title: str = "Confusion Matrix"
):
    """
    Plot confusion matrix using Plotly

    Args:
        predictions: Predicted labels
        targets: Ground truth labels
        class_names: List of class names
        normalize: Whether to normalize by row (true labels)
        title: Plot title

    Returns:
        Plotly figure object
    """
    # Compute confusion matrix
    cm = confusion_matrix(targets, predictions)

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    # Create heatmap
    if class_names is None:
        class_names = [f"Class {i}" for i in range(len(cm))]

    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=class_names,
        y=class_names,
        colorscale='Blues',
        text=np.round(cm, 2),
        texttemplate='%{text}',
        textfont={"size": 10},
        hovertemplate='Predicted: %{x}<br>Actual: %{y}<br>Value: %{z:.3f}<extra></extra>'
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        height=600,
        width=700
    )

    return fig


def plot_metrics_comparison(
    results: dict,
    model_names: List[str],
    metrics: List[str] = ['accuracy', 'f1_macro', 'f1@50'],
    title: str = "Model Comparison"
):
    """
    Plot comparison of multiple models across metrics

    Args:
        results: Dict mapping model names to metric dicts
        model_names: List of model names
        metrics: List of metric keys to compare
        title: Plot title

    Returns:
        Plotly figure object
    """
    fig = go.Figure()

    for metric in metrics:
        values = [results[model][metric] for model in model_names]

        fig.add_trace(go.Bar(
            name=metric,
            x=model_names,
            y=values,
            text=np.round(values, 3),
            textposition='auto',
            hovertemplate='%{x}<br>' + metric + ': %{y:.4f}<extra></extra>'
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Model",
        yaxis_title="Score",
        barmode='group',
        height=500,
        yaxis=dict(range=[0, 1])
    )

    return fig


def plot_training_curves(log_file: str):
    """
    Plot training curves from TensorBoard logs

    Args:
        log_file: Path to TensorBoard log directory

    Returns:
        Plotly figure object
    """
    # This would require parsing TensorBoard event files
    # For now, return a placeholder
    # You can implement this using tensorboard.backend.event_processing.event_accumulator

    fig = go.Figure()
    fig.update_layout(
        title="Training Curves",
        xaxis_title="Epoch",
        yaxis_title="Loss/Accuracy"
    )

    return fig
