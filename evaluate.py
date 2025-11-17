"""
Command-line evaluation script for MSBATN
"""
import argparse
import torch
import numpy as np
import os
from tqdm import tqdm
import json

from models import get_model
from data import VideoFeatureDataset
from torch.utils.data import DataLoader
from data.dataset import collate_fn
from evaluation.metrics import compute_metrics, get_classification_report
from utils.checkpoint import load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate MSBATN model')

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--dataset', type=str, required=True,
                        help='Path to dataset directory')
    parser.add_argument('--split', type=str, help='Path to split file')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='Directory to save results')
    parser.add_argument('--save_predictions', action='store_true',
                        help='Save predictions for each video')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use (cuda/cpu)')

    return parser.parse_args()


def main():
    args = parse_args()

    # Load checkpoint
    print("Loading checkpoint...")
    device = torch.device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device)

    config = checkpoint['config']
    print(f"Model: {config.get('model_name', 'Unknown')}")
    print(f"Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"Val Accuracy: {checkpoint.get('val_acc', 'N/A')}")

    # Build model
    print("\nBuilding model...")
    model = get_model(config['model_name'], config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    model.to(device)

    # Load dataset
    print("\nLoading dataset...")
    dataset = VideoFeatureDataset(
        dataset_path=args.dataset,
        split='test',
        split_file=args.split,
        sample_rate=1
    )

    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn
    )

    print(f"Number of test videos: {len(dataset)}")

    # Evaluate
    print("\nRunning evaluation...")

    all_predictions = []
    all_targets = []
    video_results = {}

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            # Move to device
            features = batch['features'].to(device)
            labels = batch['labels'].to(device)
            masks = batch['masks'].to(device)
            video_name = batch['video_names'][0]

            # Forward pass
            if hasattr(model, 'predict'):
                predictions, boundaries = model.predict(features)
            else:
                outputs = model(features, return_boundary=True)
                if isinstance(outputs, dict):
                    predictions = outputs['predictions'][-1]
                else:
                    predictions = outputs[-1]

            # Get predicted labels
            pred_labels = torch.argmax(predictions, dim=1)

            # Extract valid frames
            valid_len = masks[0].sum().item()
            pred_labels_np = pred_labels[0, :valid_len].cpu().numpy()
            true_labels_np = labels[0, :valid_len].cpu().numpy()

            # Collect predictions
            all_predictions.extend(pred_labels_np.tolist())
            all_targets.extend(true_labels_np.tolist())

            # Compute metrics for this video
            video_metrics = compute_metrics(
                pred_labels_np.tolist(),
                true_labels_np.tolist(),
                config['num_classes']
            )

            video_results[video_name] = {
                'predictions': pred_labels_np.tolist(),
                'targets': true_labels_np.tolist(),
                'metrics': video_metrics
            }

            # Save predictions if requested
            if args.save_predictions:
                os.makedirs(args.output_dir, exist_ok=True)
                pred_file = os.path.join(args.output_dir, f"{video_name}_pred.npy")
                np.save(pred_file, pred_labels_np)

    # Compute overall metrics
    print("\nComputing overall metrics...")
    overall_metrics = compute_metrics(
        all_predictions,
        all_targets,
        config['num_classes']
    )

    # Print results
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)

    print("\nOverall Metrics:")
    print(f"  Accuracy:        {overall_metrics['accuracy']:.4f}")
    print(f"  F1 (Macro):      {overall_metrics['f1_macro']:.4f}")
    print(f"  F1 (Weighted):   {overall_metrics['f1_weighted']:.4f}")
    print(f"  Edit Distance:   {overall_metrics['edit_distance']:.4f}")
    print(f"  F1@10:           {overall_metrics['f1@10']:.4f}")
    print(f"  F1@25:           {overall_metrics['f1@25']:.4f}")
    print(f"  F1@50:           {overall_metrics['f1@50']:.4f}")

    # Per-video results
    print("\nPer-Video Results:")
    print("-" * 80)
    print(f"{'Video Name':<40} {'Accuracy':>10} {'F1@50':>10} {'Edit':>10}")
    print("-" * 80)

    for video_name, result in sorted(video_results.items()):
        metrics = result['metrics']
        print(f"{video_name:<40} {metrics['accuracy']:>10.4f} {metrics['f1@50']:>10.4f} {metrics['edit_distance']:>10.4f}")

    print("=" * 80)

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)

    results_file = os.path.join(args.output_dir, 'evaluation_results.json')
    with open(results_file, 'w') as f:
        json.dump({
            'checkpoint': args.checkpoint,
            'dataset': args.dataset,
            'overall_metrics': overall_metrics,
            'per_video_metrics': {k: v['metrics'] for k, v in video_results.items()}
        }, f, indent=2)

    print(f"\nResults saved to: {results_file}")

    # Classification report
    if hasattr(dataset, 'actions_dict'):
        idx_to_action = {v: k for k, v in dataset.actions_dict.items()}
        class_names = [idx_to_action.get(i, f"class_{i}") for i in range(config['num_classes'])]

        report = get_classification_report(all_predictions, all_targets, class_names)

        print("\nDetailed Classification Report:")
        print(report)

        report_file = os.path.join(args.output_dir, 'classification_report.txt')
        with open(report_file, 'w') as f:
            f.write(report)

        print(f"Classification report saved to: {report_file}")


if __name__ == '__main__':
    main()
