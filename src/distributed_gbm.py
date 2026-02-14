"""
Distributed Gradient Boosting implementation using Apache Spark.

Implements data-parallel training with histogram-based split finding
and efficient AllReduce communication for histogram aggregation.
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import time
import warnings

try:
    from pyspark import SparkContext
    from pyspark.sql import SparkSession
    from pyspark.rdd import RDD
    SPARK_AVAILABLE = True
except ImportError:
    SPARK_AVAILABLE = False
    warnings.warn("PySpark not available. Distributed training will not work.")

from .tree import DecisionTree, TreeNode
from .histogram import Histogram, HistogramBuilder
from .losses import Loss, get_loss


class DataPartition:
    """
    Represents a partition of training data on one worker node.
    """
    
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        partition_id: int
    ):
        """
        Initialize data partition.
        
        Args:
            X: Feature matrix for this partition
            y: Labels for this partition
            partition_id: Unique partition identifier
        """
        self.X = X
        self.y = y
        self.partition_id = partition_id
        self.n_samples = len(X)
        self.n_features = X.shape[1] if X.ndim > 1 else 1
        
        # Computed during training
        self.gradients: Optional[np.ndarray] = None
        self.hessians: Optional[np.ndarray] = None
        self.predictions: Optional[np.ndarray] = None


class DistributedGBM:
    """
    Distributed Gradient Boosting Machine using Apache Spark.
    
    Features:
    - Data parallelism with horizontal partitioning
    - Histogram-based split finding
    - Efficient AllReduce for histogram aggregation
    - Compatible with baseline GBM interface
    """
    
    def __init__(
        self,
        spark: 'SparkSession',
        n_trees: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        n_bins: int = 256,
        min_samples_split: int = 2,
        min_gain: float = 0.0,
        lambda_reg: float = 1.0,
        gamma: float = 0.0,
        min_child_weight: float = 1.0,
        loss: str = 'squared_error',
        verbose: int = 1,
        random_state: int = 42
    ):
        """
        Initialize Distributed GBM.
        
        Args:
            spark: SparkSession instance
            n_trees: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Shrinkage rate
            n_bins: Number of histogram bins
            min_samples_split: Minimum samples to split
            min_gain: Minimum gain to split
            lambda_reg: L2 regularization
            gamma: Complexity penalty
            min_child_weight: Minimum sum of hessians in child
            loss: Loss function name
            verbose: Verbosity level
            random_state: Random seed
        """
        if not SPARK_AVAILABLE:
            raise RuntimeError("PySpark not available. Install with: pip install pyspark")
        
        self.spark = spark
        self.sc = spark.sparkContext
        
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
        self.loss_name = loss
        self.verbose = verbose
        self.random_state = random_state
        
        # Internal state
        self.loss: Optional[Loss] = None
        self.trees: List[DecisionTree] = []
        self.base_prediction: float = 0.0
        self.histogram_builder: Optional[HistogramBuilder] = None
        self.training_history: Dict[str, List[float]] = {
            'train_loss': [],
            'tree_time': [],
            'comm_time': []
        }
        
        np.random.seed(random_state)
    
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        n_partitions: Optional[int] = None
    ) -> 'DistributedGBM':
        """
        Fit the distributed gradient boosting model.
        
        Args:
            X_train: Training features (n_samples, n_features)
            y_train: Training labels (n_samples,)
            n_partitions: Number of data partitions (default: num executors)
            
        Returns:
            self
        """
        start_time = time.time()
        
        # Initialize loss function
        self.loss = get_loss(self.loss_name)
        
        # Determine number of partitions
        if n_partitions is None:
            # Use default Spark parallelism
            n_partitions = self.sc.defaultParallelism
        
        if self.verbose > 0:
            print(f"Training with {n_partitions} partitions")
            print(f"Dataset: {len(X_train)} samples, {X_train.shape[1]} features")
        
        # Partition data and create RDD
        data_rdd = self._partition_data(X_train, y_train, n_partitions)
        
        # Initialize histogram builder (on driver)
        self.histogram_builder = HistogramBuilder(
            n_bins=self.n_bins,
            bin_strategy='quantile',
            n_threads=1  # Each worker uses single thread (parallelism across workers)
        )
        
        if self.verbose > 0:
            print("Fitting bin edges...")
        
        # Fit bin edges on sampled data (on driver)
        sample_size = min(100000, len(X_train))
        sample_indices = np.random.choice(len(X_train), sample_size, replace=False)
        X_sample = X_train[sample_indices]
        self.histogram_builder.fit_bin_edges(X_sample)
        
        # Broadcast bin edges to all workers
        bin_edges_bc = self.sc.broadcast(self.histogram_builder.bin_edges)
        
        # Initialize base prediction
        self.base_prediction = self.loss.initial_prediction(y_train)
        
        if self.verbose > 0:
            print(f"Initial prediction: {self.base_prediction:.4f}")
            print(f"Starting boosting for {self.n_trees} rounds...")
        
        # Boosting iterations
        for tree_idx in range(self.n_trees):
            tree_start = time.time()
            
            # Build tree using distributed algorithm
            tree, comm_time = self._build_tree_distributed(
                data_rdd,
                bin_edges_bc,
                tree_idx
            )
            
            self.trees.append(tree)
            
            # Update predictions on workers
            tree_bc = self.sc.broadcast(tree)
            lr = self.learning_rate
            data_rdd = data_rdd.map(
                lambda part: DistributedGBM._update_partition_predictions(part, tree_bc.value, lr)
            )
            data_rdd.cache()  # Cache updated predictions
            
            # Compute training loss (gather predictions from all partitions)
            all_predictions = data_rdd.map(lambda part: part.predictions).collect()
            all_predictions = np.concatenate(all_predictions)
            train_loss = self.loss.loss(y_train, all_predictions)
            
            tree_time = time.time() - tree_start
            
            # Record metrics
            self.training_history['train_loss'].append(train_loss)
            self.training_history['tree_time'].append(tree_time)
            self.training_history['comm_time'].append(comm_time)
            
            # Logging
            if self.verbose >= 1 and (tree_idx + 1) % 10 == 0:
                comm_pct = (comm_time / tree_time) * 100
                print(f"[{tree_idx + 1:3d}/{self.n_trees}] "
                      f"Train loss: {train_loss:.4f} | "
                      f"Time: {tree_time:.2f}s | "
                      f"Comm: {comm_time:.2f}s ({comm_pct:.1f}%)")
        
        total_time = time.time() - start_time
        total_comm_time = sum(self.training_history['comm_time'])
        comm_pct = (total_comm_time / total_time) * 100
        
        if self.verbose > 0:
            print(f"\nTraining completed in {total_time:.2f} seconds")
            print(f"Communication time: {total_comm_time:.2f}s ({comm_pct:.1f}%)")
            print(f"Final train loss: {train_loss:.4f}")
        
        return self
    
    def _partition_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_partitions: int
    ) -> RDD:
        """
        Partition data and create RDD of DataPartition objects.
        
        Args:
            X: Feature matrix
            y: Labels
            n_partitions: Number of partitions
            
        Returns:
            RDD of DataPartition objects
        """
        n_samples = len(X)
        partition_size = n_samples // n_partitions
        
        partitions = []
        for i in range(n_partitions):
            start_idx = i * partition_size
            end_idx = start_idx + partition_size if i < n_partitions - 1 else n_samples
            
            partition = DataPartition(
                X=X[start_idx:end_idx],
                y=y[start_idx:end_idx],
                partition_id=i
            )
            
            # Initialize predictions
            partition.predictions = np.full(partition.n_samples, self.base_prediction, dtype=np.float32)
            
            partitions.append(partition)
        
        # Create RDD and cache it
        rdd = self.sc.parallelize(partitions, n_partitions)
        rdd.cache()
        
        return rdd
    
    def _build_tree_distributed(
        self,
        data_rdd: RDD,
        bin_edges_bc,
        tree_idx: int
    ) -> Tuple[DecisionTree, float]:
        """
        Build a single tree using distributed algorithm.
        
        Args:
            data_rdd: RDD of DataPartition objects
            bin_edges_bc: Broadcast variable containing bin edges
            tree_idx: Tree index (for logging)
            
        Returns:
            (tree, communication_time)
        """
        # Initialize tree
        tree = DecisionTree(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_gain=self.min_gain,
            lambda_reg=self.lambda_reg,
            gamma=self.gamma
        )
        
        total_comm_time = 0.0
        
        # Compute gradients and hessians on all workers (parallel, no communication)
        # Use loss_name to recreate loss object on each worker (avoids serialization issues)
        loss_name = self.loss_name
        
        def compute_grads_wrapper(part):
            from .losses import get_loss
            loss_obj = get_loss(loss_name)
            part.gradients = loss_obj.gradient(part.y, part.predictions)
            part.hessians = loss_obj.hessian(part.y, part.predictions)
            return part
        
        data_rdd = data_rdd.map(compute_grads_wrapper)
        data_rdd.cache()
        
        # Initialize root node
        # Aggregate total gradients and hessians (communication)
        comm_start = time.time()
        root_stats = data_rdd.map(
            lambda part: (part.gradients.sum(), part.hessians.sum(), part.n_samples)
        ).reduce(
            lambda a, b: (a[0] + b[0], a[1] + b[1], a[2] + b[2])
        )
        total_comm_time += time.time() - comm_start
        
        root = TreeNode(node_id=0, depth=0)
        root.sum_gradients = root_stats[0]
        root.sum_hessians = root_stats[1]
        root.n_instances = root_stats[2]
        tree.root = root
        tree.n_nodes = 1
        
        # Queue of nodes to process: (node, instance_mask_on_each_partition)
        # We'll track which instances belong to each node using partition-local masks
        queue = [(root, None)]  # None means all instances
        
        while queue:
            node, node_masks = queue.pop(0)
            
            # Check stopping criteria
            if node.depth >= self.max_depth or node.n_instances < self.min_samples_split:
                node.set_leaf_value(tree._compute_leaf_value(node.sum_gradients, node.sum_hessians))
                continue
            
            # Build local histograms on each worker (parallel, no communication)
            n_bins = self.n_bins
            local_hists_rdd = data_rdd.map(
                lambda part: DistributedGBM._build_local_histogram(
                    part, bin_edges_bc.value, node_masks, n_bins
                )
            )
            
            # Aggregate histograms (AllReduce - communication)
            comm_start = time.time()
            global_hist = local_hists_rdd.reduce(
                lambda h1, h2: DistributedGBM._merge_histograms(h1, h2)
            )
            total_comm_time += time.time() - comm_start
            
            # Find best split (on driver)
            best_split = self._find_best_split(global_hist)
            
            # Check if split is valid
            if best_split['feature'] is None or best_split['gain'] <= self.min_gain:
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
            
            # Compute instance counts for children (small communication)
            comm_start = time.time()
            split_info_bc = self.sc.broadcast((feature_idx, split_value))
            child_counts = data_rdd.map(
                lambda part: DistributedGBM._count_child_instances(part, split_info_bc.value, node_masks)
            ).reduce(lambda a, b: (a[0] + b[0], a[1] + b[1]))
            total_comm_time += time.time() - comm_start
            
            left_child.n_instances = child_counts[0]
            right_child.n_instances = child_counts[1]
            
            # Create masks for children (will be used in next iteration)
            # Note: In a real implementation, we'd track these more efficiently
            # For simplicity, we'll recompute from split info
            left_masks = (feature_idx, split_value, 'left')
            right_masks = (feature_idx, split_value, 'right')
            
            # Add children to queue
            queue.append((left_child, left_masks))
            queue.append((right_child, right_masks))
        
        return tree, total_comm_time
    
    # Removed _compute_gradients_hessians - now done inline to avoid serialization issues
    
    @staticmethod
    def _build_local_histogram(
        partition: DataPartition,
        bin_edges: Dict,
        node_mask_info: Optional[Tuple],
        n_bins: int
    ) -> Histogram:
        """Build local histogram on a partition."""
        # Create histogram
        hist = Histogram(partition.n_features, n_bins)
        
        # Determine which instances belong to this node
        if node_mask_info is None:
            # All instances
            instances = np.arange(partition.n_samples)
        else:
            # Filter based on split criterion
            feature_idx, split_value, direction = node_mask_info
            if direction == 'left':
                instances = np.where(partition.X[:, feature_idx] <= split_value)[0]
            else:
                instances = np.where(partition.X[:, feature_idx] > split_value)[0]
        
        # Build histogram for these instances
        for feat_idx in range(partition.n_features):
            feature_values = partition.X[instances, feat_idx]
            edges = bin_edges[feat_idx]
            
            # Digitize
            bin_indices = np.digitize(feature_values, edges) - 1
            bin_indices = np.clip(bin_indices, 0, n_bins - 1)
            
            # Accumulate
            for i, instance_idx in enumerate(instances):
                bin_idx = bin_indices[i]
                hist.accumulate(
                    feat_idx,
                    bin_idx,
                    partition.gradients[instance_idx],
                    partition.hessians[instance_idx]
                )
        
        return hist
    
    @staticmethod
    def _merge_histograms(hist1: Histogram, hist2: Histogram) -> Histogram:
        """Merge two histograms."""
        result = Histogram(hist1.n_features, hist1.n_bins)
        result.data = hist1.data + hist2.data
        return result
    
    def _find_best_split(self, hist: Histogram) -> Dict:
        """Find best split from aggregated histogram (runs on driver)."""
        return self.histogram_builder.find_best_split(
            hist,
            lambda_reg=self.lambda_reg,
            gamma=self.gamma,
            min_child_weight=self.min_child_weight
        )
    
    @staticmethod
    def _count_child_instances(
        partition: DataPartition,
        split_info: Tuple[int, float],
        parent_mask_info: Optional[Tuple]
    ) -> Tuple[int, int]:
        """Count instances going to left and right children."""
        feature_idx, split_value = split_info
        
        # Get parent instances
        if parent_mask_info is None:
            instances = np.arange(partition.n_samples)
        else:
            parent_feat, parent_val, direction = parent_mask_info
            if direction == 'left':
                instances = np.where(partition.X[:, parent_feat] <= parent_val)[0]
            else:
                instances = np.where(partition.X[:, parent_feat] > parent_val)[0]
        
        # Split
        feature_values = partition.X[instances, feature_idx]
        left_count = np.sum(feature_values <= split_value)
        right_count = len(instances) - left_count
        
        return (left_count, right_count)
    
    @staticmethod
    def _update_partition_predictions(
        partition: DataPartition,
        tree: DecisionTree,
        learning_rate: float
    ) -> DataPartition:
        """Update predictions on a partition with new tree."""
        tree_preds = tree.predict(partition.X)
        partition.predictions += learning_rate * tree_preds
        return partition
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions (runs on driver).
        
        Args:
            X: Feature matrix
            
        Returns:
            Predictions
        """
        if not self.trees:
            raise ValueError("Model not trained yet. Call fit() first.")
        
        predictions = np.full(len(X), self.base_prediction, dtype=np.float32)
        
        for tree in self.trees:
            predictions += self.learning_rate * tree.predict(X)
        
        return predictions
    
    def get_communication_stats(self) -> Dict[str, Any]:
        """Get communication statistics."""
        total_time = sum(self.training_history['tree_time'])
        total_comm = sum(self.training_history['comm_time'])
        
        return {
            'total_time': total_time,
            'total_comm_time': total_comm,
            'comm_percentage': (total_comm / total_time * 100) if total_time > 0 else 0,
            'avg_comm_per_tree': total_comm / len(self.trees) if self.trees else 0
        }
