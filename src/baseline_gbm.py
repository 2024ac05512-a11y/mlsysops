"""
Sequential (baseline) gradient boosting implementation.

This serves as the reference implementation for correctness validation
and performance comparison with the distributed version.
"""

import numpy as np
from typing import List, Dict, Any, Optional
import time
import warnings

from .tree import DecisionTree, TreeNode
from .histogram import HistogramBuilder
from .losses import Loss, get_loss
from .utils import evaluate_regression, evaluate_classification


class GradientBoostingMachine:
    """
    Sequential Gradient Boosting Machine with histogram-based split finding.
    
    Implements XGBoost-style training with:
    - Histogram-based approximate split finding
    - Second-order gradient information (Hessians)
    - L2 regularization
    - Early stopping
    """
    
    def __init__(
        self,
        n_trees: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        n_bins: int = 256,
        min_samples_split: int = 2,
        min_gain: float = 0.0,
        lambda_reg: float = 1.0,
        gamma: float = 0.0,
        min_child_weight: float = 1.0,
        subsample: float = 1.0,
        colsample: float = 1.0,
        loss: str = 'squared_error',
        early_stopping_rounds: Optional[int] = None,
        verbose: int = 1,
        random_state: int = 42,
        n_threads: int = 4
    ):
        """
        Initialize GBM.
        
        Args:
            n_trees: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Shrinkage rate (eta)
            n_bins: Number of histogram bins
            min_samples_split: Minimum samples to split a node
            min_gain: Minimum gain to split
            lambda_reg: L2 regularization
            gamma: Minimum loss reduction (complexity penalty)
            min_child_weight: Minimum sum of hessians in a child
            subsample: Fraction of samples to use per tree
            colsample: Fraction of features to use per tree
            loss: Loss function ('squared_error', 'log_loss')
            early_stopping_rounds: Stop if no improvement for N rounds
            verbose: Verbosity level (0=silent, 1=progress, 2=detailed)
            random_state: Random seed
            n_threads: Number of threads for histogram building
        """
        # Model parameters
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_bins = n_bins
        self.min_samples_split = min_samples_split
        self.min_gain = min_gain
        self.lambda_reg = lambda_reg
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample = colsample
        self.loss_name = loss
        self.early_stopping_rounds = early_stopping_rounds
        self.verbose = verbose
        self.random_state = random_state
        self.n_threads = n_threads
        
        # Internal state
        self.loss: Optional[Loss] = None
        self.trees: List[DecisionTree] = []
        self.base_prediction: float = 0.0
        self.histogram_builder: Optional[HistogramBuilder] = None
        self.training_history: Dict[str, List[float]] = {
            'train_loss': [],
            'val_loss': [],
            'tree_time': []
        }
        
        np.random.seed(random_state)
    
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> 'GradientBoostingMachine':
        """
        Fit the gradient boosting model.
        
        Args:
            X_train: Training features (n_samples, n_features)
            y_train: Training labels (n_samples,)
            X_val: Validation features (optional, for early stopping)
            y_val: Validation labels (optional)
            
        Returns:
            self
        """
        start_time = time.time()
        
        # Initialize loss function
        self.loss = get_loss(self.loss_name)
        
        # Initialize histogram builder
        self.histogram_builder = HistogramBuilder(
            n_bins=self.n_bins,
            bin_strategy='quantile',
            n_threads=self.n_threads
        )
        
        if self.verbose > 0:
            print(f"Fitting bin edges on {len(X_train)} samples...")
        
        # Fit bin edges on training data
        self.histogram_builder.fit_bin_edges(X_train)
        
        # Initialize base prediction (F₀)
        self.base_prediction = self.loss.initial_prediction(y_train)
        predictions = np.full(len(y_train), self.base_prediction, dtype=np.float32)
        
        if X_val is not None:
            val_predictions = np.full(len(X_val), self.base_prediction, dtype=np.float32)
        
        if self.verbose > 0:
            print(f"Initial prediction: {self.base_prediction:.4f}")
            print(f"Starting boosting for {self.n_trees} rounds...")
        
        # Early stopping tracking
        best_val_loss = np.inf
        rounds_without_improvement = 0
        
        # Boosting iterations
        for tree_idx in range(self.n_trees):
            tree_start = time.time()
            
            # Compute gradients and hessians
            gradients = self.loss.gradient(y_train, predictions)
            hessians = self.loss.hessian(y_train, predictions)
            
            # Subsample data (if enabled)
            if self.subsample < 1.0:
                n_samples = len(X_train)
                n_subsample = int(n_samples * self.subsample)
                indices = np.random.choice(n_samples, n_subsample, replace=False)
                X_sub = X_train[indices]
                grad_sub = gradients[indices]
                hess_sub = hessians[indices]
            else:
                X_sub = X_train
                grad_sub = gradients
                hess_sub = hessians
                indices = np.arange(len(X_train))
            
            # Build tree
            tree = self._build_tree(X_sub, grad_sub, hess_sub)
            self.trees.append(tree)
            
            # Update predictions
            tree_predictions = tree.predict(X_train)
            predictions += self.learning_rate * tree_predictions
            
            # Compute training loss
            train_loss = self.loss.loss(y_train, predictions)
            self.training_history['train_loss'].append(train_loss)
            
            # Compute validation loss (if provided)
            if X_val is not None:
                tree_val_pred = tree.predict(X_val)
                val_predictions += self.learning_rate * tree_val_pred
                val_loss = self.loss.loss(y_val, val_predictions)
                self.training_history['val_loss'].append(val_loss)
            else:
                val_loss = None
            
            # Track tree training time
            tree_time = time.time() - tree_start
            self.training_history['tree_time'].append(tree_time)
            
            # Logging
            if self.verbose >= 1 and (tree_idx + 1) % 10 == 0:
                msg = f"[{tree_idx + 1:3d}/{self.n_trees}] Train loss: {train_loss:.4f}"
                if val_loss is not None:
                    msg += f", Val loss: {val_loss:.4f}"
                msg += f" ({tree_time:.2f}s)"
                print(msg)
            
            # Early stopping
            if self.early_stopping_rounds is not None and X_val is not None:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    rounds_without_improvement = 0
                else:
                    rounds_without_improvement += 1
                
                if rounds_without_improvement >= self.early_stopping_rounds:
                    if self.verbose > 0:
                        print(f"Early stopping at round {tree_idx + 1}")
                    break
        
        total_time = time.time() - start_time
        
        if self.verbose > 0:
            print(f"\nTraining completed in {total_time:.2f} seconds")
            print(f"Final train loss: {train_loss:.4f}")
            if val_loss is not None:
                print(f"Final val loss: {val_loss:.4f}")
        
        return self
    
    def _build_tree(
        self,
        X: np.ndarray,
        gradients: np.ndarray,
        hessians: np.ndarray
    ) -> DecisionTree:
        """
        Build a single decision tree using histogram-based split finding.
        
        Args:
            X: Feature matrix for this tree
            gradients: Gradient array
            hessians: Hessian array
            
        Returns:
            Trained decision tree
        """
        tree = DecisionTree(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_gain=self.min_gain,
            lambda_reg=self.lambda_reg,
            gamma=self.gamma
        )
        
        # Initialize root node
        root = TreeNode(node_id=0, depth=0)
        root.n_instances = len(X)
        root.sum_gradients = gradients.sum()
        root.sum_hessians = hessians.sum()
        tree.root = root
        tree.n_nodes = 1
        
        # Queue of nodes to process (node, instance_mask)
        queue = [(root, np.ones(len(X), dtype=bool))]
        
        while queue:
            node, instance_mask = queue.pop(0)
            
            # Check stopping criteria
            if node.depth >= self.max_depth:
                # Make it a leaf
                node.set_leaf_value(tree._compute_leaf_value(node.sum_gradients, node.sum_hessians))
                continue
            
            if node.n_instances < self.min_samples_split:
                # Make it a leaf
                node.set_leaf_value(tree._compute_leaf_value(node.sum_gradients, node.sum_hessians))
                continue
            
            # Build histogram for this node
            hist = self.histogram_builder.build_histogram(
                X, gradients, hessians, instance_mask
            )
            
            # Find best split
            best_split = self.histogram_builder.find_best_split(
                hist,
                lambda_reg=self.lambda_reg,
                gamma=self.gamma,
                min_child_weight=self.min_child_weight
            )
            
            # Check if split is valid
            if best_split['feature'] is None or best_split['gain'] <= self.min_gain:
                # Make it a leaf
                node.set_leaf_value(tree._compute_leaf_value(node.sum_gradients, node.sum_hessians))
                continue
            
            # Apply split
            feature_idx = best_split['feature']
            bin_idx = best_split['bin']
            split_value = self.histogram_builder.get_split_value(feature_idx, bin_idx)
            
            node.set_split(feature_idx, split_value, best_split['gain'])
            
            # Create children
            left_child = TreeNode(node_id=tree.n_nodes, depth=node.depth + 1)
            left_child.sum_gradients = best_split['G_L']
            left_child.sum_hessians = best_split['H_L']
            
            right_child = TreeNode(node_id=tree.n_nodes + 1, depth=node.depth + 1)
            right_child.sum_gradients = best_split['G_R']
            right_child.sum_hessians = best_split['H_R']
            
            node.left_child = left_child
            node.right_child = right_child
            tree.n_nodes += 2
            
            # Split instances
            left_mask = instance_mask & (X[:, feature_idx] <= split_value)
            right_mask = instance_mask & (X[:, feature_idx] > split_value)
            
            left_child.n_instances = left_mask.sum()
            right_child.n_instances = right_mask.sum()
            
            # Add children to queue
            queue.append((left_child, left_mask))
            queue.append((right_child, right_mask))
        
        return tree
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            
        Returns:
            Predictions (n_samples,)
        """
        if not self.trees:
            raise ValueError("Model not trained yet. Call fit() first.")
        
        # Start with base prediction
        predictions = np.full(len(X), self.base_prediction, dtype=np.float32)
        
        # Add contributions from each tree
        for tree in self.trees:
            predictions += self.learning_rate * tree.predict(X)
        
        return predictions
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probabilities for classification.
        
        Args:
            X: Feature matrix
            
        Returns:
            Probabilities for positive class
        """
        raw_predictions = self.predict(X)
        
        # Apply sigmoid for binary classification
        if isinstance(self.loss, type(get_loss('log_loss'))):
            from .losses import LogLoss
            return LogLoss.sigmoid(raw_predictions)
        else:
            warnings.warn("predict_proba called on non-classification model")
            return raw_predictions
    
    def get_feature_importance(self) -> Dict[int, float]:
        """
        Compute feature importance based on split gains.
        
        Returns:
            Dictionary mapping feature_idx -> total gain
        """
        importance = {}
        
        def traverse(node: TreeNode):
            if node is None or node.is_leaf():
                return
            
            # Add this node's gain to feature importance
            feat_idx = node.split_feature
            if feat_idx not in importance:
                importance[feat_idx] = 0.0
            importance[feat_idx] += node.split_gain
            
            # Recurse
            traverse(node.left_child)
            traverse(node.right_child)
        
        # Traverse all trees
        for tree in self.trees:
            traverse(tree.root)
        
        return importance
    
    def get_model_size(self) -> Dict[str, Any]:
        """
        Get model size statistics.
        
        Returns:
            Dictionary with model statistics
        """
        total_nodes = sum(tree.n_nodes for tree in self.trees)
        total_leaves = sum(tree.get_n_leaves() for tree in self.trees)
        avg_depth = np.mean([tree.get_depth() for tree in self.trees])
        
        return {
            'n_trees': len(self.trees),
            'total_nodes': total_nodes,
            'total_leaves': total_leaves,
            'avg_depth': avg_depth,
            'avg_nodes_per_tree': total_nodes / len(self.trees) if self.trees else 0
        }
