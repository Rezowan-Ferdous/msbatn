"""
Training pipeline for MSBATN and other models
"""
import os
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from typing import Dict, Optional
import time

from training.losses import MSBATNLoss
from evaluation.metrics import compute_metrics


class Trainer:
    """
    Universal trainer for temporal action segmentation models
    """

    def __init__(
        self,
        model: nn.Module,
        config: dict,
        device: torch.device,
        checkpoint_dir: str = './checkpoints',
        log_dir: str = './logs'
    ):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.log_dir = log_dir

        # Create directories
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        # Initialize optimizer
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.get('learning_rate', 0.0005),
            weight_decay=config.get('weight_decay', 1e-4)
        )

        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )

        # Loss function
        self.criterion = MSBATNLoss(
            num_classes=config['num_classes'],
            num_stages=config.get('num_stages', 4),
            tmse_weight=config.get('tmse_weight', 0.15),
            boundary_weight=config.get('boundary_weight', 1.0)
        )

        # TensorBoard writer
        self.writer = SummaryWriter(log_dir)

        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0

    def train_epoch(self, dataloader, epoch: int):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = len(dataloader)

        pbar = tqdm(dataloader, desc=f'Epoch {epoch}')

        for batch_idx, batch in enumerate(pbar):
            # Move data to device
            features = batch['features'].to(self.device)
            labels = batch['labels'].to(self.device)
            boundaries = batch['boundaries'].to(self.device)
            masks = batch['masks'].to(self.device)

            # Forward pass
            self.optimizer.zero_grad()

            outputs = self.model(features, return_boundary=True)

            # Compute loss
            targets = {
                'labels': labels,
                'boundaries': boundaries,
                'masks': masks
            }

            loss_dict = self.criterion(outputs, targets)
            loss = loss_dict['total']

            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            # Update metrics
            total_loss += loss.item()

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'seg': f'{loss_dict["segmentation"].item():.4f}',
                'boundary': f'{loss_dict["boundary"].item():.4f}'
            })

            # Log to tensorboard
            global_step = epoch * num_batches + batch_idx
            self.writer.add_scalar('Train/Loss', loss.item(), global_step)
            self.writer.add_scalar('Train/SegmentationLoss', loss_dict['segmentation'].item(), global_step)
            self.writer.add_scalar('Train/BoundaryLoss', loss_dict['boundary'].item(), global_step)

        avg_loss = total_loss / num_batches
        return avg_loss

    @torch.no_grad()
    def validate(self, dataloader, epoch: int):
        """Validate on validation set"""
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_targets = []

        for batch in tqdm(dataloader, desc='Validation'):
            # Move data to device
            features = batch['features'].to(self.device)
            labels = batch['labels'].to(self.device)
            boundaries = batch['boundaries'].to(self.device)
            masks = batch['masks'].to(self.device)

            # Forward pass
            outputs = self.model(features, return_boundary=True)

            # Compute loss
            targets = {
                'labels': labels,
                'boundaries': boundaries,
                'masks': masks
            }

            loss_dict = self.criterion(outputs, targets)
            total_loss += loss_dict['total'].item()

            # Get predictions
            predictions = outputs['predictions'][-1]  # Final stage
            pred_labels = torch.argmax(predictions, dim=1)  # (B, T)

            # Collect for metrics (only valid frames)
            for i in range(labels.shape[0]):
                valid_len = masks[i].sum().item()
                all_predictions.extend(pred_labels[i, :valid_len].cpu().numpy())
                all_targets.extend(labels[i, :valid_len].cpu().numpy())

        # Compute metrics
        avg_loss = total_loss / len(dataloader)
        metrics = compute_metrics(all_predictions, all_targets, self.config['num_classes'])

        # Log to tensorboard
        self.writer.add_scalar('Val/Loss', avg_loss, epoch)
        self.writer.add_scalar('Val/Accuracy', metrics['accuracy'], epoch)
        self.writer.add_scalar('Val/F1_Macro', metrics['f1_macro'], epoch)

        return avg_loss, metrics

    def train(self, train_loader, val_loader, num_epochs: int):
        """
        Full training loop

        Args:
            train_loader: Training dataloader
            val_loader: Validation dataloader
            num_epochs: Number of epochs to train
        """
        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        start_time = time.time()

        for epoch in range(num_epochs):
            self.current_epoch = epoch

            # Train
            train_loss = self.train_epoch(train_loader, epoch)

            # Validate
            val_loss, val_metrics = self.validate(val_loader, epoch)

            # Learning rate scheduling
            self.scheduler.step(val_loss)

            # Print epoch summary
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_loss:.4f}")
            print(f"  Val Accuracy: {val_metrics['accuracy']:.4f}")
            print(f"  Val F1 (Macro): {val_metrics['f1_macro']:.4f}")
            print(f"  Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")

            # Save checkpoint
            self.save_checkpoint(epoch, val_loss, val_metrics['accuracy'])

            # Save best model
            if val_metrics['accuracy'] > self.best_val_acc:
                self.best_val_acc = val_metrics['accuracy']
                self.save_checkpoint(epoch, val_loss, val_metrics['accuracy'], is_best=True)
                print(f"  ✓ New best model! Accuracy: {self.best_val_acc:.4f}")

        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time/3600:.2f} hours")
        print(f"Best validation accuracy: {self.best_val_acc:.4f}")

        self.writer.close()

    def save_checkpoint(
        self,
        epoch: int,
        val_loss: float,
        val_acc: float,
        is_best: bool = False
    ):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'val_acc': val_acc,
            'config': self.config
        }

        # Save latest checkpoint
        checkpoint_path = os.path.join(self.checkpoint_dir, 'latest.pth')
        torch.save(checkpoint, checkpoint_path)

        # Save epoch checkpoint
        if epoch % 10 == 0:
            epoch_path = os.path.join(self.checkpoint_dir, f'epoch_{epoch}.pth')
            torch.save(checkpoint, epoch_path)

        # Save best checkpoint
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best.pth')
            torch.save(checkpoint, best_path)

    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']

        print(f"Loaded checkpoint from epoch {self.current_epoch}")
        print(f"  Val Loss: {checkpoint['val_loss']:.4f}")
        print(f"  Val Acc: {checkpoint['val_acc']:.4f}")

        return checkpoint
