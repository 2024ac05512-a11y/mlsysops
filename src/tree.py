"""
Decision tree data structures for gradient boosting.

Implements tree nodes and complete decision tree with methods for
training, prediction, and serialization.
"""

import numpy as np
from typing import Optional, List, Dict, Any


class TreeNode:
    """
    Represents a single node in a decision tree.
    
    A node can be either:
    - Internal node: has split_feature and split_value
    - Leaf node: has leaf_value
    """
    
    def __init__(self, node_id: int = 0, depth: int = 0):
        """
        Initialize a tree node.
        
        Args:
            node_id: Unique identifier for this node
            depth: Depth in the tree (root = 0)
        """
        self.node_id = node_id
        self.depth = depth
        
        # Split information (for internal nodes)
        self.split_feature: Optional[int] = None
        self.split_value: Optional[float] = None
        self.split_gain: float = 0.0
        
        # Children (for internal nodes)
        self.left_child: Optional['TreeNode'] = None
        self.right_child: Optional['TreeNode'] = None
        
        # Leaf information
        self.leaf_value: Optional[float] = None
        
        # Statistics
        self.n_instances: int = 0
        self.sum_gradients: float = 0.0
        self.sum_hessians: float = 0.0
    
    def is_leaf(self) -> bool:
        """Check if this node is a leaf."""
        return self.leaf_value is not None
    
    def set_split(self, feature: int, value: float, gain: float):
        """Set split information for an internal node."""
        self.split_feature = feature
        self.split_value = value
        self.split_gain = gain
    
    def set_leaf_value(self, value: float):
        """Set leaf value."""
        self.leaf_value = value
    
    def predict(self, x: np.ndarray) -> float:
        """
        Predict for a single instance.
        
        Args:
            x: Feature vector (shape: [n_features])
            
        Returns:
            Prediction value
        """
        if self.is_leaf():
            return self.leaf_value
        
        # Navigate to appropriate child
        if x[self.split_feature] <= self.split_value:
            return self.left_child.predict(x)
        else:
            return self.right_child.predict(x)
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize node to dictionary."""
        result = {
            'node_id': self.node_id,
            'depth': self.depth,
            'n_instances': self.n_instances,
            'sum_gradients': self.sum_gradients,
            'sum_hessians': self.sum_hessians
        }
        
        if self.is_leaf():
            result['leaf_value'] = self.leaf_value
        else:
            result['split_feature'] = self.split_feature
            result['split_value'] = self.split_value
            result['split_gain'] = self.split_gain
            result['left'] = self.left_child.to_dict()
            result['right'] = self.right_child.to_dict()
        
        return result


class DecisionTree:
    """
    A single decision tree for gradient boosting.
    
    Uses histogram-based split finding with XGBoost-style gain calculation.
    """
    
    def __init__(
        self,
        max_depth: int = 6,
        min_samples_split: int = 2,
        min_gain: float = 0.0,
        lambda_reg: float = 1.0,
        gamma: float = 0.0
    ):
        """
        Initialize decision tree.
        
        Args:
            max_depth: Maximum tree depth
            min_samples_split: Minimum samples required to split
            min_gain: Minimum gain required to split
            lambda_reg: L2 regularization parameter
            gamma: Minimum loss reduction required to split (complexity penalty)
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_gain = min_gain
        self.lambda_reg = lambda_reg
        self.gamma = gamma
        
        self.root: Optional[TreeNode] = None
        self.n_nodes = 0
    
    def _compute_leaf_value(self, sum_grad: float, sum_hess: float) -> float:
        """
        Compute optimal leaf value using XGBoost formula.
        
        w* = -G / (H + λ)
        
        Args:
            sum_grad: Sum of gradients in this leaf
            sum_hess: Sum of hessians in this leaf
            
        Returns:
            Optimal leaf weight
        """
        return -sum_grad / (sum_hess + self.lambda_reg)
    
    def _compute_gain(
        self,
        G_L: float, H_L: float,
        G_R: float, H_R: float,
        G_total: float, H_total: float
    ) -> float:
        """
        Compute split gain using XGBoost formula.
        
        Gain = 0.5 * [(G_L)²/(H_L + λ) + (G_R)²/(H_R + λ) - (G)²/(H + λ)] - γ
        
        Args:
            G_L, H_L: Left child gradient/hessian sums
            G_R, H_R: Right child gradient/hessian sums
            G_total, H_total: Parent gradient/hessian sums
            
        Returns:
            Split gain
        """
        gain_left = (G_L ** 2) / (H_L + self.lambda_reg)
        gain_right = (G_R ** 2) / (H_R + self.lambda_reg)
        gain_parent = (G_total ** 2) / (H_total + self.lambda_reg)
        
        gain = 0.5 * (gain_left + gain_right - gain_parent) - self.gamma
        return gain
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize tree to dictionary."""
        return {
            'max_depth': self.max_depth,
            'min_samples_split': self.min_samples_split,
            'min_gain': self.min_gain,
            'lambda_reg': self.lambda_reg,
            'gamma': self.gamma,
            'n_nodes': self.n_nodes,
            'root': self.root.to_dict() if self.root else None
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict for multiple instances.
        
        Args:
            X: Feature matrix (shape: [n_samples, n_features])
            
        Returns:
            Predictions (shape: [n_samples])
        """
        if self.root is None:
            raise ValueError("Tree not trained yet")
        
        return np.array([self.root.predict(x) for x in X])
    
    def get_depth(self) -> int:
        """Get actual depth of the tree."""
        def _get_depth(node: Optional[TreeNode]) -> int:
            if node is None or node.is_leaf():
                return 0
            return 1 + max(_get_depth(node.left_child), _get_depth(node.right_child))
        
        return _get_depth(self.root)
    
    def get_n_leaves(self) -> int:
        """Count number of leaf nodes."""
        def _count_leaves(node: Optional[TreeNode]) -> int:
            if node is None:
                return 0
            if node.is_leaf():
                return 1
            return _count_leaves(node.left_child) + _count_leaves(node.right_child)
        
        return _count_leaves(self.root)
