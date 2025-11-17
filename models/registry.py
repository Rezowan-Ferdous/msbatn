"""
Model Registry for Scalable Model Management
Easily add new models for comparison and benchmarking
"""
import torch.nn as nn
from typing import Dict, Callable, Type


# Global registry to store all models
MODEL_REGISTRY: Dict[str, Callable] = {}


def register_model(name: str):
    """
    Decorator to register a model in the registry

    Usage:
        @register_model('my_model')
        class MyModel(nn.Module):
            def __init__(self, config):
                super().__init__()
                # ... model implementation

        # Or for functions:
        @register_model('my_model')
        def build_my_model(config):
            return MyModel(config)
    """
    def decorator(model_cls_or_fn):
        if name in MODEL_REGISTRY:
            print(f"Warning: Model '{name}' already registered. Overwriting.")

        MODEL_REGISTRY[name] = model_cls_or_fn
        return model_cls_or_fn

    return decorator


def get_model(name: str, config: dict) -> nn.Module:
    """
    Get a model from the registry

    Args:
        name: Model name
        config: Model configuration dict

    Returns:
        Instantiated model

    Raises:
        ValueError: If model not found in registry
    """
    if name not in MODEL_REGISTRY:
        available = ', '.join(MODEL_REGISTRY.keys())
        raise ValueError(
            f"Model '{name}' not found in registry. "
            f"Available models: {available}"
        )

    model_cls_or_fn = MODEL_REGISTRY[name]

    # If it's a class, instantiate it
    if isinstance(model_cls_or_fn, type):
        return model_cls_or_fn(config)
    # If it's a function, call it
    else:
        return model_cls_or_fn(config)


def list_models():
    """List all registered models"""
    return list(MODEL_REGISTRY.keys())


# Register MSBATN model
from models.msbatn import build_msbatn

register_model('msbatn')(build_msbatn)


# Example: Register a baseline TCN-only model for comparison
@register_model('tcn_baseline')
def build_tcn_baseline(config):
    """Simple TCN baseline without transformer"""
    from models.tcn import MultiStageTCN

    return MultiStageTCN(
        num_stages=config.get('num_stages', 4),
        num_layers=config.get('num_layers', 10),
        num_f_maps=config.get('num_f_maps', 64),
        dim=config.get('input_dim', 2048),
        num_classes=config.get('num_classes', 10),
        dropout=config.get('dropout', 0.5)
    )


# Example: Register a simple baseline for demonstration
@register_model('simple_baseline')
def build_simple_baseline(config):
    """Very simple baseline model"""
    import torch.nn as nn

    class SimpleBaseline(nn.Module):
        def __init__(self, input_dim, num_classes):
            super().__init__()
            self.conv = nn.Conv1d(input_dim, num_classes, 1)

        def forward(self, x):
            return [self.conv(x)]

    return SimpleBaseline(
        config.get('input_dim', 2048),
        config.get('num_classes', 10)
    )


# You can easily add more models here!
# @register_model('your_new_model')
# def build_your_new_model(config):
#     return YourModel(config)
