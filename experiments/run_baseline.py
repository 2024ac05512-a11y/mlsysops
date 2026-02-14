"""
Run baseline (sequential) experiments.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pickle
import argparse
import json
import time
from src.baseline_gbm import GradientBoostingMachine
from src.utils import evaluate_regression, evaluate_classification, Timer


def load_dataset(filename: str):
    """Load dataset from pickle file."""
    with open(filename, 'rb') as f:
        data = pickle.load(f)
    return data['X_train'], data['X_test'], data['y_train'], data['y_test']


def run_experiment(
    X_train, X_test, y_train, y_test,
    n_trees: int = 100,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    n_bins: int = 256,
    task: str = 'regression'
):
    """Run single experiment."""
    print(f"\nRunning experiment:")
    print(f"  Trees: {n_trees}, Depth: {max_depth}, LR: {learning_rate}, Bins: {n_bins}")
    
    # Train model
    gbm = GradientBoostingMachine(
        n_trees=n_trees,
        max_depth=max_depth,
        learning_rate=learning_rate,
        n_bins=n_bins,
        loss='squared_error' if task == 'regression' else 'log_loss',
        verbose=1
    )
    
    with Timer("Training"):
        gbm.fit(X_train, y_train)
    
    training_time = gbm.training_history['tree_time']
    total_time = sum(training_time)
    
    # Make predictions
    with Timer("Prediction"):
        if task == 'regression':
            y_pred = gbm.predict(X_test)
            metrics = evaluate_regression(y_test, y_pred)
        else:
            y_pred_proba = gbm.predict_proba(X_test)
            metrics = evaluate_classification(y_test, y_pred_proba)
    
    # Get model statistics
    model_stats = gbm.get_model_size()
    
    results = {
        'training_time': total_time,
        'avg_tree_time': np.mean(training_time),
        'std_tree_time': np.std(training_time),
        'metrics': metrics,
        'model_stats': model_stats,
        'config': {
            'n_trees': n_trees,
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'n_bins': n_bins
        }
    }
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Run baseline experiments')
    parser.add_argument('--data', type=str, required=True, help='Dataset file')
    parser.add_argument('--task', type=str, default='regression', choices=['regression', 'classification'])
    parser.add_argument('--trees', type=int, default=100, help='Number of trees')
    parser.add_argument('--depth', type=int, default=6, help='Max tree depth')
    parser.add_argument('--lr', type=float, default=0.1, help='Learning rate')
    parser.add_argument('--bins', type=int, default=256, help='Number of bins')
    parser.add_argument('--output', type=str, default='../results/metrics/baseline_results.json')
    
    args = parser.parse_args()
    
    # Load dataset
    print(f"Loading dataset: {args.data}")
    X_train, X_test, y_train, y_test = load_dataset(args.data)
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    
    # Run experiment
    results = run_experiment(
        X_train, X_test, y_train, y_test,
        n_trees=args.trees,
        max_depth=args.depth,
        learning_rate=args.lr,
        n_bins=args.bins,
        task=args.task
    )
    
    # Print results
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"Training time: {results['training_time']:.2f}s")
    print(f"Avg tree time: {results['avg_tree_time']:.4f}s")
    print("\nMetrics:")
    for key, value in results['metrics'].items():
        print(f"  {key}: {value:.4f}")
    print("\nModel stats:")
    for key, value in results['model_stats'].items():
        print(f"  {key}: {value}")
    
    # Save results
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        # Convert numpy types to Python types for JSON serialization
        def convert(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        json.dump(results, f, indent=2, default=convert)
    
    print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
