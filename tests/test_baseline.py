"""
Tests for baseline (sequential) gradient boosting implementation.
"""

import pytest
import numpy as np
from sklearn.datasets import make_regression, make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.baseline_gbm import GradientBoostingMachine
from src.losses import SquaredError, LogLoss


class TestBaselineGBM:
    """Test suite for GradientBoostingMachine."""
    
    def test_initialization(self):
        """Test model initialization."""
        gbm = GradientBoostingMachine(n_trees=10, max_depth=3)
        assert gbm.n_trees == 10
        assert gbm.max_depth == 3
        assert len(gbm.trees) == 0
    
    def test_regression_simple(self):
        """Test simple regression task."""
        # Generate data
        X, y = make_regression(n_samples=1000, n_features=10, noise=10, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train model
        gbm = GradientBoostingMachine(
            n_trees=50,
            max_depth=4,
            learning_rate=0.1,
            n_bins=32,
            verbose=0
        )
        gbm.fit(X_train, y_train)
        
        # Check model was trained
        assert len(gbm.trees) == 50
        
        # Make predictions
        y_pred = gbm.predict(X_test)
        
        # Check predictions are reasonable
        mse = mean_squared_error(y_test, y_pred)
        assert mse < 5000  # Should achieve decent fit
        
        # Check R²
        from src.utils import evaluate_regression
        metrics = evaluate_regression(y_test, y_pred)
        assert metrics['r2'] > 0.5  # Should explain >50% variance
    
    def test_classification_simple(self):
        """Test simple binary classification task."""
        # Generate data
        X, y = make_classification(n_samples=1000, n_features=10, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train model
        gbm = GradientBoostingMachine(
            n_trees=50,
            max_depth=4,
            learning_rate=0.1,
            loss='log_loss',
            verbose=0
        )
        gbm.fit(X_train, y_train)
        
        # Get predictions
        y_pred_proba = gbm.predict_proba(X_test)
        y_pred = (y_pred_proba >= 0.5).astype(int)
        
        # Check accuracy
        acc = accuracy_score(y_test, y_pred)
        assert acc > 0.7  # Should achieve >70% accuracy
    
    def test_early_stopping(self):
        """Test early stopping mechanism."""
        X, y = make_regression(n_samples=1000, n_features=10, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        
        gbm = GradientBoostingMachine(
            n_trees=100,
            max_depth=4,
            early_stopping_rounds=10,
            verbose=0
        )
        gbm.fit(X_train, y_train, X_val, y_val)
        
        # Should stop before 100 trees
        assert len(gbm.trees) < 100
    
    def test_feature_importance(self):
        """Test feature importance extraction."""
        X, y = make_regression(n_samples=1000, n_features=10, random_state=42)
        
        gbm = GradientBoostingMachine(n_trees=10, verbose=0)
        gbm.fit(X, y)
        
        importance = gbm.get_feature_importance()
        
        # Should have importance for some features
        assert len(importance) > 0
        assert all(v >= 0 for v in importance.values())
    
    def test_model_size(self):
        """Test model size statistics."""
        X, y = make_regression(n_samples=500, n_features=5, random_state=42)
        
        gbm = GradientBoostingMachine(n_trees=10, max_depth=3, verbose=0)
        gbm.fit(X, y)
        
        stats = gbm.get_model_size()
        
        assert stats['n_trees'] == 10
        assert stats['total_nodes'] > 0
        assert stats['total_leaves'] > 0
        assert stats['avg_depth'] > 0


def test_loss_functions():
    """Test different loss functions."""
    # Squared error
    loss = SquaredError()
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.5, 2.5, 2.5])
    
    grad = loss.gradient(y_true, y_pred)
    hess = loss.hessian(y_true, y_pred)
    
    assert grad.shape == y_true.shape
    assert hess.shape == y_true.shape
    assert np.all(hess == 1.0)  # Constant hessian for squared error
    
    # Log loss
    log_loss = LogLoss()
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0.1, 0.9, 0.8, 0.2])
    
    grad = log_loss.gradient(y_true, y_pred)
    hess = log_loss.hessian(y_true, y_pred)
    
    assert grad.shape == y_true.shape
    assert hess.shape == y_true.shape
    assert np.all((hess >= 0) & (hess <= 0.25))  # Hessian bounded for log loss


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
