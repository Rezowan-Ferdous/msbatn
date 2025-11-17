"""
Command-line training script for MSBATN
"""
import argparse
import torch
import yaml
import os

from models import get_model
from data import create_dataloaders
from training import Trainer
from utils.config import load_config


def parse_args():
    parser = argparse.ArgumentParser(description='Train MSBATN model')

    parser.add_argument('--config', type=str, default='configs/default.yaml',
                        help='Path to configuration file')
    parser.add_argument('--dataset', type=str, help='Override dataset path')
    parser.add_argument('--epochs', type=int, help='Override number of epochs')
    parser.add_argument('--batch_size', type=int, help='Override batch size')
    parser.add_argument('--lr', type=float, help='Override learning rate')
    parser.add_argument('--checkpoint_dir', type=str, help='Override checkpoint directory')
    parser.add_argument('--resume', type=str, help='Resume from checkpoint')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use (cuda/cpu)')

    return parser.parse_args()


def main():
    args = parse_args()

    # Load configuration
    config = load_config(args.config)

    # Override config with command-line arguments
    if args.dataset:
        config['dataset']['path'] = args.dataset
    if args.epochs:
        config['training']['num_epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.lr:
        config['training']['learning_rate'] = args.lr
    if args.checkpoint_dir:
        config['paths']['checkpoints'] = args.checkpoint_dir

    print("=" * 80)
    print("MSBATN Training")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(yaml.dump(config, default_flow_style=False))

    # Set device
    device = torch.device(args.device)
    print(f"\nUsing device: {device}")

    # Build model
    print(f"\nBuilding model: {config['model']['name']}")
    model_config = {**config['model'], **config['training']}
    model = get_model(config['model']['name'], model_config)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create dataloaders
    print("\nLoading dataset...")
    dataloaders = create_dataloaders(
        dataset_path=config['dataset']['path'],
        batch_size=config['training']['batch_size'],
        num_workers=config['training']['num_workers'],
        train_split_file=config['dataset'].get('train_split'),
        val_split_file=config['dataset'].get('val_split'),
        sample_rate=config['training']['sample_rate']
    )

    if 'train' not in dataloaders:
        raise ValueError("Training dataloader not created. Check dataset path and split files.")

    if 'val' not in dataloaders:
        print("Warning: No validation dataloader. Using training data for validation.")
        dataloaders['val'] = dataloaders['train']

    print(f"Training samples: {len(dataloaders['train'].dataset)}")
    print(f"Validation samples: {len(dataloaders['val'].dataset)}")

    # Create trainer
    trainer = Trainer(
        model=model,
        config=model_config,
        device=device,
        checkpoint_dir=config['paths']['checkpoints'],
        log_dir=config['paths']['logs']
    )

    # Resume from checkpoint if specified
    if args.resume:
        print(f"\nResuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)

    # Train
    print("\nStarting training...")
    print("=" * 80)

    trainer.train(
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        num_epochs=config['training']['num_epochs']
    )

    print("\n" + "=" * 80)
    print("Training completed!")
    print(f"Best validation accuracy: {trainer.best_val_acc:.4f}")
    print(f"Checkpoints saved to: {config['paths']['checkpoints']}")
    print("=" * 80)


if __name__ == '__main__':
    main()
