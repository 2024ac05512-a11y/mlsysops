"""
Utility functions for data loading, evaluation, and visualization.
"""

import numpy as np
import time
from typing import Tuple, Dict, Any, Optional
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
import warnings


def load_synthetic_data(
    n_samples: int = 10000,
    n_features: int = 20,
    n_informative: int = 15,
    task: str = 'regression',
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic dataset for testing.
    
    Args:
        n_samples: Number of samples
        n_features: Total number of features
        n_informative: Number of informative features
        task: 'regression' or 'classification'
        random_state: Random seed
        
    Returns:
        X, y: Feature matrix and labels
    """
    from sklearn.datasets import make_regression, make_classification
    
    if task == 'regression':
        X, y = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_informative,
            noise=10.0,
            random_state=random_state
        )
    elif task == 'classification':
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_informative,
            n_redundant=n_features - n_informative,
            n_classes=2,
            random_state=random_state
        )
    else:
        raise ValueError(f"Unknown task: {task}")
    
    return X, y


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Evaluate regression metrics.
    
    Args:
        y_true: True labels
        y_pred: Predictions
        
    Returns:
        Dictionary of metrics
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    
    # R² score
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2
    }


def evaluate_classification(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Evaluate classification metrics.
    
    Args:
        y_true: True labels (0 or 1)
        y_pred_proba: Predicted probabilities
        threshold: Classification threshold
        
    Returns:
        Dictionary of metrics
    """
    # Convert probabilities to binary predictions
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    # Accuracy
    accuracy = accuracy_score(y_true, y_pred)
    
    # AUC (if probabilities are available)
    try:
        auc = roc_auc_score(y_true, y_pred_proba)
    except:
        auc = np.nan
    
    # Precision, Recall, F1
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'accuracy': accuracy,
        'auc': auc,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


class Timer:
    """Simple timer context manager."""
    
    def __init__(self, name: str = "Operation"):
        self.name = name
        self.start_time = None
        self.elapsed = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, *args):
        self.elapsed = time.time() - self.start_time
        print(f"{self.name} took {self.elapsed:.2f} seconds")


def profile_function(func):
    """Decorator to profile function execution time."""
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"{func.__name__} took {elapsed:.4f} seconds")
        return result
    return wrapper


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into train and test sets.
    
    Args:
        X: Feature matrix
        y: Labels
        test_size: Fraction for test set
        random_state: Random seed
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def compute_speedup(sequential_time: float, parallel_time: float, n_nodes: int) -> Dict[str, float]:
    """
    Compute speedup metrics.
    
    Args:
        sequential_time: Time for sequential execution
        parallel_time: Time for parallel execution
        n_nodes: Number of parallel nodes
        
    Returns:
        Dictionary with speedup metrics
    """
    speedup = sequential_time / parallel_time if parallel_time > 0 else 0.0
    efficiency = speedup / n_nodes if n_nodes > 0 else 0.0
    
    return {
        'sequential_time': sequential_time,
        'parallel_time': parallel_time,
        'n_nodes': n_nodes,
        'speedup': speedup,
        'efficiency': efficiency * 100  # as percentage
    }


def format_bytes(num_bytes: int) -> str:
    """Format bytes to human-readable string."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if num_bytes < 1024.0:
            return f"{num_bytes:.2f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.2f} PB"


def estimate_memory(n_samples: int, n_features: int, n_bins: int = 256) -> Dict[str, str]:
    """
    Estimate memory requirements.
    
    Args:
        n_samples: Number of samples
        n_features: Number of features
        n_bins: Number of bins per feature
        
    Returns:
        Dictionary with memory estimates
    """
    # Data matrix (float32)
    data_mem = n_samples * n_features * 4
    
    # Gradients and hessians (float32)
    grad_hess_mem = n_samples * 2 * 4
    
    # Histogram (float32)
    hist_mem = n_features * n_bins * 2 * 4
    
    # Total
    total_mem = data_mem + grad_hess_mem + hist_mem
    
    return {
        'data': format_bytes(data_mem),
        'gradients_hessians': format_bytes(grad_hess_mem),
        'histogram': format_bytes(hist_mem),
        'total': format_bytes(total_mem)
    }


def estimate_communication_cost(
    n_features: int,
    n_bins: int,
    tree_depth: int,
    n_trees: int
) -> Dict[str, Any]:
    """
    Estimate communication cost for distributed training.
    
    Args:
        n_features: Number of features
        n_bins: Number of bins
        tree_depth: Maximum tree depth
        n_trees: Number of trees
        
    Returns:
        Dictionary with communication estimates
    """
    # Histogram size (float32, 2 values per bin)
    hist_size = n_features * n_bins * 2 * 4
    
    # Per tree: histogram AllReduce at each level
    per_tree_comm = hist_size * tree_depth
    
    # Total for all trees
    total_comm = per_tree_comm * n_trees
    
    return {
        'histogram_size': format_bytes(hist_size),
        'per_tree': format_bytes(per_tree_comm),
        'total': format_bytes(total_comm),
        'n_trees': n_trees,
        'tree_depth': tree_depth
    }
