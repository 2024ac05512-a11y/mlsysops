"""
Loss functions for gradient boosting.

Implements various loss functions with their gradients and hessians
for different ML tasks (regression, classification).
"""

import numpy as np
from abc import ABC, abstractmethod


class Loss(ABC):
    """Abstract base class for loss functions."""
    
    @abstractmethod
    def loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute the loss."""
        pass
    
    @abstractmethod
    def gradient(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Compute the gradient (first derivative)."""
        pass
    
    @abstractmethod
    def hessian(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Compute the hessian (second derivative)."""
        pass
    
    @abstractmethod
    def initial_prediction(self, y: np.ndarray) -> float:
        """Compute the initial prediction (before any trees)."""
        pass


class SquaredError(Loss):
    """
    Squared error loss for regression.
    
    L(y, f(x)) = 0.5 * (y - f(x))^2
    
    First derivative: ∂L/∂f = -(y - f(x)) = f(x) - y
    Second derivative: ∂²L/∂f² = 1
    """
    
    def loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean squared error."""
        return 0.5 * np.mean((y_true - y_pred) ** 2)
    
    def gradient(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """
        Gradient of squared error.
        Returns: pred - true (residuals with sign flipped)
        """
        return y_pred - y_true
    
    def hessian(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """
        Hessian of squared error (constant = 1).
        """
        return np.ones_like(y_true)
    
    def initial_prediction(self, y: np.ndarray) -> float:
        """Mean of target values."""
        return np.mean(y)


class LogLoss(Loss):
    """
    Logistic loss for binary classification.
    
    L(y, f(x)) = log(1 + exp(-y * f(x))) where y ∈ {-1, +1}
    
    Or equivalently for y ∈ {0, 1}:
    L(y, p) = -y*log(p) - (1-y)*log(1-p) where p = sigmoid(f(x))
    
    First derivative: ∂L/∂f = p - y where p = sigmoid(f)
    Second derivative: ∂²L/∂f² = p * (1 - p)
    """
    
    def __init__(self, eps: float = 1e-15):
        """
        Args:
            eps: Small constant for numerical stability
        """
        self.eps = eps
    
    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        """Numerically stable sigmoid function."""
        return np.where(
            x >= 0,
            1 / (1 + np.exp(-x)),
            np.exp(x) / (1 + np.exp(x))
        )
    
    def loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Binary cross-entropy loss.
        
        Args:
            y_true: True labels (0 or 1)
            y_pred: Raw prediction scores (logits)
        """
        p = self.sigmoid(y_pred)
        p = np.clip(p, self.eps, 1 - self.eps)
        return -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))
    
    def gradient(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """
        Gradient for logistic loss.
        
        Returns: p - y where p = sigmoid(pred)
        """
        p = self.sigmoid(y_pred)
        return p - y_true
    
    def hessian(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """
        Hessian for logistic loss.
        
        Returns: p * (1 - p)
        """
        p = self.sigmoid(y_pred)
        return p * (1 - p)
    
    def initial_prediction(self, y: np.ndarray) -> float:
        """
        Initial prediction: log-odds of positive class.
        
        f0 = log(p / (1-p)) where p = fraction of positive examples
        """
        p = np.mean(y)
        p = np.clip(p, self.eps, 1 - self.eps)
        return np.log(p / (1 - p))


class MAELoss(Loss):
    """
    Mean Absolute Error (L1 loss) for regression.
    
    L(y, f(x)) = |y - f(x)|
    
    First derivative: ∂L/∂f = sign(f(x) - y)
    Second derivative: ∂²L/∂f² = 0 (almost everywhere), use constant for stability
    """
    
    def loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean absolute error."""
        return np.mean(np.abs(y_true - y_pred))
    
    def gradient(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """
        Gradient of MAE.
        Returns: sign(pred - true)
        """
        return np.sign(y_pred - y_true)
    
    def hessian(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """
        Hessian of MAE (use constant for XGBoost-style second-order method).
        """
        return np.ones_like(y_true)
    
    def initial_prediction(self, y: np.ndarray) -> float:
        """Median of target values (optimal for L1 loss)."""
        return np.median(y)


def get_loss(name: str) -> Loss:
    """
    Factory function to get loss by name.
    
    Args:
        name: One of 'squared_error', 'log_loss', 'mae'
        
    Returns:
        Loss instance
    """
    losses = {
        'squared_error': SquaredError,
        'mse': SquaredError,
        'log_loss': LogLoss,
        'binary_crossentropy': LogLoss,
        'mae': MAELoss,
        'l1': MAELoss
    }
    
    if name not in losses:
        raise ValueError(f"Unknown loss: {name}. Available: {list(losses.keys())}")
    
    return losses[name]()
