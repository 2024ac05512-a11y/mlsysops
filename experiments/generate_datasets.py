"""
Generate synthetic datasets for benchmarking.
"""

import numpy as np
import argparse
import os
from sklearn.datasets import make_regression, make_classification
from sklearn.model_selection import train_test_split
import pickle


def generate_regression_dataset(
    n_samples: int,
    n_features: int,
    n_informative: int,
    noise: float = 10.0,
    random_state: int = 42
):
    """Generate synthetic regression dataset."""
    print(f"Generating regression dataset: {n_samples} samples, {n_features} features")
    
    X, y = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        noise=noise,
        random_state=random_state
    )
    
    return X, y


def generate_classification_dataset(
    n_samples: int,
    n_features: int,
    n_informative: int,
    random_state: int = 42
):
    """Generate synthetic classification dataset."""
    print(f"Generating classification dataset: {n_samples} samples, {n_features} features")
    
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=max(0, n_features - n_informative),
        n_classes=2,
        random_state=random_state
    )
    
    return X, y


def save_dataset(X, y, filename: str, test_size: float = 0.2):
    """Save dataset to file."""
    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    
    data = {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test
    }
    
    with open(filename, 'wb') as f:
        pickle.dump(data, f)
    
    print(f"Saved dataset to {filename}")
    print(f"  Train: {len(X_train)} samples")
    print(f"  Test: {len(X_test)} samples")


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic datasets')
    parser.add_argument('--output-dir', type=str, default='../data', help='Output directory')
    parser.add_argument('--task', type=str, default='regression', choices=['regression', 'classification'])
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Generate datasets of various sizes
    configs = [
        {'name': 'tiny', 'n_samples': 1000, 'n_features': 10, 'n_informative': 8},
        {'name': 'small', 'n_samples': 10000, 'n_features': 50, 'n_informative': 30},
        {'name': 'medium', 'n_samples': 100000, 'n_features': 100, 'n_informative': 70},
        {'name': 'large', 'n_samples': 1000000, 'n_features': 500, 'n_informative': 300},
    ]
    
    for config in configs:
        print(f"\n{'='*60}")
        print(f"Generating {config['name']} dataset")
        print(f"{'='*60}")
        
        if args.task == 'regression':
            X, y = generate_regression_dataset(
                n_samples=config['n_samples'],
                n_features=config['n_features'],
                n_informative=config['n_informative']
            )
        else:
            X, y = generate_classification_dataset(
                n_samples=config['n_samples'],
                n_features=config['n_features'],
                n_informative=config['n_informative']
            )
        
        filename = os.path.join(args.output_dir, f"{args.task}_{config['name']}.pkl")
        save_dataset(X, y, filename)
    
    print(f"\n{'='*60}")
    print("All datasets generated successfully!")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
