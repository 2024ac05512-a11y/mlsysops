"""
Histogram-based split finding for gradient boosting.

Implements efficient histogram construction and best split finding
using quantile-based binning strategy.
"""

import numpy as np
from typing import Tuple, Dict, Optional, List
from concurrent.futures import ThreadPoolExecutor
import warnings


class Histogram:
    """
    Histogram for efficient split finding.
    
    Stores gradient and hessian sums for each bin of each feature.
    Shape: (n_features, n_bins, 2) where [:, :, 0] = gradients, [:, :, 1] = hessians
    """
    
    def __init__(self, n_features: int, n_bins: int):
        """
        Initialize histogram.
        
        Args:
            n_features: Number of features
            n_bins: Number of bins per feature
        """
        self.n_features = n_features
        self.n_bins = n_bins
        self.data = np.zeros((n_features, n_bins, 2), dtype=np.float32)
    
    def accumulate(self, feature_idx: int, bin_idx: int, gradient: float, hessian: float):
        """
        Add a single instance's gradient/hessian to histogram.
        
        Args:
            feature_idx: Feature index
            bin_idx: Bin index for this feature
            gradient: Gradient value
            hessian: Hessian value
        """
        self.data[feature_idx, bin_idx, 0] += gradient
        self.data[feature_idx, bin_idx, 1] += hessian
    
    def merge(self, other: 'Histogram'):
        """
        Merge another histogram into this one (in-place).
        
        Used for aggregating histograms from multiple workers.
        
        Args:
            other: Another histogram with same shape
        """
        assert self.data.shape == other.data.shape, "Histogram shapes must match"
        self.data += other.data
    
    def reset(self):
        """Reset histogram to zeros."""
        self.data.fill(0)
    
    def copy(self) -> 'Histogram':
        """Create a deep copy of this histogram."""
        new_hist = Histogram(self.n_features, self.n_bins)
        new_hist.data = self.data.copy()
        return new_hist


class HistogramBuilder:
    """
    Builds histograms for split finding with quantile-based binning.
    """
    
    def __init__(
        self,
        n_bins: int = 256,
        bin_strategy: str = 'quantile',
        n_threads: int = 4
    ):
        """
        Initialize histogram builder.
        
        Args:
            n_bins: Number of bins per feature
            bin_strategy: 'quantile' or 'uniform'
            n_threads: Number of threads for parallel histogram building
        """
        self.n_bins = n_bins
        self.bin_strategy = bin_strategy
        self.n_threads = n_threads
        self.bin_edges: Optional[Dict[int, np.ndarray]] = None
    
    def fit_bin_edges(self, X: np.ndarray, max_samples: int = 100000):
        """
        Compute bin edges for all features.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            max_samples: Maximum samples to use for computing quantiles (for efficiency)
        """
        n_samples, n_features = X.shape
        
        # Subsample if dataset is too large
        if n_samples > max_samples:
            indices = np.random.choice(n_samples, max_samples, replace=False)
            X_sample = X[indices]
        else:
            X_sample = X
        
        self.bin_edges = {}
        
        for feat_idx in range(n_features):
            feature_values = X_sample[:, feat_idx]
            
            # Remove NaN values
            feature_values = feature_values[~np.isnan(feature_values)]
            
            if len(feature_values) == 0:
                # Handle all-NaN feature
                self.bin_edges[feat_idx] = np.array([-np.inf, np.inf])
                continue
            
            if self.bin_strategy == 'quantile':
                # Quantile-based binning (better for skewed distributions)
                percentiles = np.linspace(0, 100, self.n_bins + 1)
                edges = np.percentile(feature_values, percentiles)
                
                # Remove duplicate edges (can happen with discrete features)
                edges = np.unique(edges)
                
                # Ensure we have at least 2 edges
                if len(edges) < 2:
                    edges = np.array([feature_values.min(), feature_values.max()])
            
            elif self.bin_strategy == 'uniform':
                # Uniform binning
                edges = np.linspace(
                    feature_values.min(),
                    feature_values.max(),
                    self.n_bins + 1
                )
            
            else:
                raise ValueError(f"Unknown bin_strategy: {self.bin_strategy}")
            
            # Adjust first and last edges to handle boundary cases
            edges[0] = -np.inf
            edges[-1] = np.inf
            
            self.bin_edges[feat_idx] = edges
    
    def build_histogram(
        self,
        X: np.ndarray,
        gradients: np.ndarray,
        hessians: np.ndarray,
        instance_mask: Optional[np.ndarray] = None
    ) -> Histogram:
        """
        Build histogram for a node.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            gradients: Gradient array (n_samples,)
            hessians: Hessian array (n_samples,)
            instance_mask: Boolean mask for instances in this node (optional)
            
        Returns:
            Histogram object
        """
        if self.bin_edges is None:
            raise ValueError("Must call fit_bin_edges first")
        
        n_samples, n_features = X.shape
        
        # Apply instance mask
        if instance_mask is not None:
            X = X[instance_mask]
            gradients = gradients[instance_mask]
            hessians = hessians[instance_mask]
        
        n_instances = len(X)
        
        # Create histogram
        hist = Histogram(n_features, self.n_bins)
        
        # Build histogram for each feature
        if self.n_threads > 1 and n_features > self.n_threads:
            # Parallel histogram building
            self._build_histogram_parallel(X, gradients, hessians, hist)
        else:
            # Sequential histogram building
            self._build_histogram_sequential(X, gradients, hessians, hist)
        
        return hist
    
    def _build_histogram_sequential(
        self,
        X: np.ndarray,
        gradients: np.ndarray,
        hessians: np.ndarray,
        hist: Histogram
    ):
        """Build histogram sequentially."""
        n_instances, n_features = X.shape
        
        for feat_idx in range(n_features):
            feature_values = X[:, feat_idx]
            edges = self.bin_edges[feat_idx]
            
            # Digitize: assign each value to a bin
            # Returns indices in range [1, len(edges)], so subtract 1
            bin_indices = np.digitize(feature_values, edges) - 1
            
            # Clamp to valid range [0, n_bins-1]
            bin_indices = np.clip(bin_indices, 0, self.n_bins - 1)
            
            # Accumulate gradients and hessians into histogram
            for i in range(n_instances):
                bin_idx = bin_indices[i]
                hist.data[feat_idx, bin_idx, 0] += gradients[i]
                hist.data[feat_idx, bin_idx, 1] += hessians[i]
    
    def _build_histogram_parallel(
        self,
        X: np.ndarray,
        gradients: np.ndarray,
        hessians: np.ndarray,
        hist: Histogram
    ):
        """Build histogram in parallel using thread pool."""
        n_features = X.shape[1]
        
        def process_feature(feat_idx: int):
            """Process a single feature."""
            feature_values = X[:, feat_idx]
            edges = self.bin_edges[feat_idx]
            
            # Digitize
            bin_indices = np.digitize(feature_values, edges) - 1
            bin_indices = np.clip(bin_indices, 0, self.n_bins - 1)
            
            # Create local histogram for this feature
            local_hist = np.zeros((self.n_bins, 2), dtype=np.float32)
            
            # Accumulate using numpy bincount (faster than loop)
            for bin_idx in range(self.n_bins):
                mask = (bin_indices == bin_idx)
                local_hist[bin_idx, 0] = gradients[mask].sum()
                local_hist[bin_idx, 1] = hessians[mask].sum()
            
            return feat_idx, local_hist
        
        # Process features in parallel
        with ThreadPoolExecutor(max_workers=self.n_threads) as executor:
            results = executor.map(process_feature, range(n_features))
        
        # Merge results into main histogram
        for feat_idx, local_hist in results:
            hist.data[feat_idx] = local_hist
    
    def find_best_split(
        self,
        hist: Histogram,
        lambda_reg: float = 1.0,
        gamma: float = 0.0,
        min_child_weight: float = 1.0
    ) -> Dict:
        """
        Find the best split point from histogram.
        
        Args:
            hist: Histogram object
            lambda_reg: L2 regularization parameter
            gamma: Minimum loss reduction (complexity penalty)
            min_child_weight: Minimum sum of hessians in a child
            
        Returns:
            Dictionary with split information:
            {
                'feature': best feature index,
                'bin': best bin index,
                'gain': split gain,
                'G_L': left gradient sum,
                'H_L': left hessian sum,
                'G_R': right gradient sum,
                'H_R': right hessian sum
            }
        """
        best_gain = -np.inf
        best_split = {
            'feature': None,
            'bin': None,
            'gain': best_gain,
            'G_L': 0.0,
            'H_L': 0.0,
            'G_R': 0.0,
            'H_R': 0.0
        }
        
        n_features, n_bins, _ = hist.data.shape
        
        # Search over all features
        for feat_idx in range(n_features):
            # Cumulative sums for efficient left/right split computation
            G_cumsum = np.cumsum(hist.data[feat_idx, :, 0])
            H_cumsum = np.cumsum(hist.data[feat_idx, :, 1])
            
            G_total = G_cumsum[-1]
            H_total = H_cumsum[-1]
            
            # Try all possible split points
            for bin_idx in range(n_bins - 1):  # Don't split at last bin
                G_L = G_cumsum[bin_idx]
                H_L = H_cumsum[bin_idx]
                G_R = G_total - G_L
                H_R = H_total - H_L
                
                # Check minimum child weight constraint
                if H_L < min_child_weight or H_R < min_child_weight:
                    continue
                
                # Compute gain using XGBoost formula
                gain_left = (G_L ** 2) / (H_L + lambda_reg)
                gain_right = (G_R ** 2) / (H_R + lambda_reg)
                gain_parent = (G_total ** 2) / (H_total + lambda_reg)
                
                gain = 0.5 * (gain_left + gain_right - gain_parent) - gamma
                
                # Update best split
                if gain > best_gain:
                    best_gain = gain
                    best_split = {
                        'feature': feat_idx,
                        'bin': bin_idx,
                        'gain': gain,
                        'G_L': G_L,
                        'H_L': H_L,
                        'G_R': G_R,
                        'H_R': H_R
                    }
        
        return best_split
    
    def get_split_value(self, feature_idx: int, bin_idx: int) -> float:
        """
        Get the actual split threshold value for a feature and bin.
        
        Args:
            feature_idx: Feature index
            bin_idx: Bin index
            
        Returns:
            Split threshold value
        """
        if self.bin_edges is None or feature_idx not in self.bin_edges:
            raise ValueError("Bin edges not computed")
        
        edges = self.bin_edges[feature_idx]
        
        # Split threshold is the upper edge of the bin
        if bin_idx + 1 < len(edges):
            return edges[bin_idx + 1]
        else:
            return edges[-1]
