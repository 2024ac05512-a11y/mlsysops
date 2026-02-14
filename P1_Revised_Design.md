# ML System Optimization - Assignment 2
## [P1] Revised Design - Distributed Gradient Boosting Implementation

**Group - 6**
- ANISH RADHAKRISHNAN SHOBHA KAITHASSERY (2024ad05344)
- NELLUTLA AKSHAY (2024ac05875)
- NAVIN C CHACKO (2024ac05637)
- MONIKA (2024ac05512)
- NEERAJ (2024ac05695)

**Date:** January 31, 2026

---

## 1. Executive Summary

This document provides the revised design for implementing a distributed gradient boosting system, building upon the initial design from Assignment 1. We detail the complete implementation architecture, development environment, execution platform choices, and concrete implementation strategies.

### Key Decisions:
- **Implementation Language**: Python 3.11+ with NumPy, PySpark
- **Distributed Framework**: Apache Spark 3.5+ (Standalone or cluster mode)
- **Computation Backend**: XGBoost library for local computation, custom distributed layer
- **Development Environment**: Local development with Docker, cloud deployment for scalability tests
- **Testing Framework**: pytest for unit tests, custom benchmarking suite for performance

---

## 2. Architecture Overview - Revised

### 2.1 System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     MASTER NODE                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  Spark Driver                                        │  │
│  │  - Model Coordinator                                 │  │
│  │  - Tree Aggregator                                   │  │
│  │  - Hyperparameter Manager                            │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                            │
                            │ Broadcast: Model State
                            │ Collect: Histograms
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
┌───────▼────────┐  ┌───────▼────────┐  ┌──────▼──────────┐
│  WORKER NODE 1 │  │  WORKER NODE 2 │  │  WORKER NODE P  │
│  ┌──────────┐  │  │  ┌──────────┐  │  │  ┌──────────┐   │
│  │ Data     │  │  │  │ Data     │  │  │  │ Data     │   │
│  │ Partition│  │  │  │ Partition│  │  │  │ Partition│   │
│  │ D₁       │  │  │  │ D₂       │  │  │  │ Dₚ       │   │
│  └──────────┘  │  │  └──────────┘  │  │  └──────────┘   │
│  ┌──────────┐  │  │  ┌──────────┐  │  │  ┌──────────┐   │
│  │ Local    │  │  │  │ Local    │  │  │  │ Local    │   │
│  │ Histogram│  │  │  │ Histogram│  │  │  │ Histogram│   │
│  │ Builder  │  │  │  │ Builder  │  │  │  │ Builder  │   │
│  └──────────┘  │  │  └──────────┘  │  │  └──────────┘   │
│  ┌──────────┐  │  │  ┌──────────┐  │  │  ┌──────────┐   │
│  │ Thread   │  │  │  │ Thread   │  │  │  │ Thread   │   │
│  │ Pool     │  │  │  │ Pool     │  │  │  │ Pool     │   │
│  │ (C cores)│  │  │  │ (C cores)│  │  │  │ (C cores)│   │
│  └──────────┘  │  │  └──────────┘  │  │  └──────────┘   │
└────────────────┘  └────────────────┘  └─────────────────┘
```

### 2.2 Three-Level Parallelism Strategy

1. **Inter-Node Data Parallelism** (Coarse-grained)
   - Each worker processes a disjoint subset of training data
   - Minimal communication during gradient computation
   
2. **Intra-Node Feature Parallelism** (Medium-grained)
   - Multiple threads process different features simultaneously
   - Shared-memory parallelism within each node
   
3. **SIMD Vectorization** (Fine-grained)
   - NumPy vectorized operations for histogram accumulation
   - Hardware-level parallelism

---

## 3. Development Environment

### 3.1 Software Stack

| Component | Technology | Version | Purpose |
|-----------|-----------|---------|---------|
| Programming Language | Python | 3.11+ | Main implementation |
| Data Processing | NumPy | 1.26+ | Numerical computations |
| Distributed Computing | Apache Spark | 3.5+ | Data distribution & coordination |
| Distributed Interface | PySpark | 3.5+ | Python API for Spark |
| ML Library | Scikit-learn | 1.4+ | Baseline comparisons |
| XGBoost | XGBoost | 2.0+ | Single-node baseline |
| Plotting | Matplotlib, Seaborn | Latest | Visualization |
| Testing | pytest | 8.0+ | Unit and integration tests |
| Profiling | cProfile, line_profiler | Latest | Performance profiling |
| Version Control | Git | Latest | Code management |

### 3.2 Hardware Requirements

**Development Environment (Local):**
- CPU: 8+ cores (for multi-threaded testing)
- RAM: 16GB+ (for moderate datasets)
- Storage: 50GB+ SSD
- OS: Linux/macOS (preferred) or Windows with WSL2

**Production Environment (Cloud/Cluster):**
- Multiple nodes: 4-32 nodes for scalability testing
- Per-node specs:
  - CPU: 16-32 cores
  - RAM: 32-64GB
  - Network: 10 Gbps interconnect (for low-latency communication)
  - Storage: Fast local SSD + distributed file system (HDFS/S3)

### 3.3 Execution Platforms

**Option 1: Local Spark Cluster (Development)**
- Spark Standalone mode on local machine
- Simulates distributed execution with multiple executors
- Good for debugging and initial testing

**Option 2: Docker Compose Cluster (Testing)**
- Multi-container setup simulating distributed environment
- Easy reproducibility
- Good for integration testing

**Option 3: Cloud Platform (Production/Benchmarking)**
- AWS EMR / Google Dataproc / Azure HDInsight
- True distributed environment with network overhead
- Required for realistic performance evaluation

---

## 4. Detailed Implementation Design

### 4.1 Data Structures

#### 4.1.1 Training Data Representation

```python
class DataPartition:
    """
    Represents a partition of training data on one worker node.
    """
    def __init__(self):
        self.X: np.ndarray          # Feature matrix (n_local × m)
        self.y: np.ndarray          # Labels (n_local,)
        self.gradients: np.ndarray  # Gradients (n_local,)
        self.hessians: np.ndarray   # Hessians (n_local,)
        self.instance_ids: np.ndarray  # Global instance IDs
        
    # For sparse data
    self.X_sparse: scipy.sparse.csr_matrix  # CSR format
    self.is_sparse: bool
```

#### 4.1.2 Histogram Representation

```python
class Histogram:
    """
    Histogram for split finding. Shape: (n_features, n_bins, 2)
    [:, :, 0] = gradient sums
    [:, :, 1] = hessian sums
    """
    def __init__(self, n_features: int, n_bins: int):
        self.data = np.zeros((n_features, n_bins, 2), dtype=np.float32)
        
    def accumulate(self, feature_idx, bin_idx, gradient, hessian):
        self.data[feature_idx, bin_idx, 0] += gradient
        self.data[feature_idx, bin_idx, 1] += hessian
        
    def merge(self, other: 'Histogram'):
        """Merge another histogram into this one (for aggregation)"""
        self.data += other.data
```

#### 4.1.3 Tree Structure

```python
class TreeNode:
    """Represents a node in the decision tree."""
    def __init__(self, node_id: int):
        self.node_id = node_id
        self.split_feature = None
        self.split_value = None
        self.split_gain = 0.0
        self.left_child = None
        self.right_child = None
        self.leaf_value = None  # Only for leaf nodes
        self.instance_count = 0
        self.sum_gradients = 0.0
        self.sum_hessians = 0.0
        
class DecisionTree:
    """A single decision tree in the ensemble."""
    def __init__(self):
        self.root = TreeNode(0)
        self.nodes = {0: self.root}
        self.n_nodes = 1
```

### 4.2 Core Algorithms

#### 4.2.1 Distributed Training Loop (Master)

```python
def train_distributed_gbm(
    spark_context,
    data_rdd,  # RDD of DataPartition objects
    n_trees: int = 100,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    n_bins: int = 256
):
    """
    Main distributed training loop.
    
    Pseudocode:
    1. Initialize model F₀(x) = 0
    2. For t in 1 to n_trees:
        a. Broadcast current model to all workers
        b. Workers compute gradients and hessians
        c. Build tree:
            - Workers compute local histograms
            - Master aggregates histograms (AllReduce)
            - Master finds best split
            - Repeat for each tree level
        d. Update model: F_t = F_{t-1} + learning_rate * tree_t
    3. Return ensemble model
    """
    
    model = []  # List of trees
    predictions = None  # Current predictions
    
    for tree_idx in range(n_trees):
        # Step 1: Broadcast current predictions
        pred_broadcast = spark_context.broadcast(predictions)
        
        # Step 2: Compute gradients and hessians (map operation)
        grad_hess_rdd = data_rdd.map(
            lambda partition: compute_gradients(partition, pred_broadcast.value)
        )
        
        # Step 3: Build tree using distributed histogram method
        tree = build_tree_distributed(
            spark_context,
            grad_hess_rdd,
            max_depth,
            n_bins
        )
        
        # Step 4: Update model
        model.append(tree)
        
        # Step 5: Update predictions
        tree_broadcast = spark_context.broadcast(tree)
        predictions_rdd = grad_hess_rdd.map(
            lambda partition: update_predictions(partition, tree_broadcast.value)
        )
        predictions = predictions_rdd.collect()  # Gather all predictions
        
    return model
```

#### 4.2.2 Histogram-Based Split Finding (Worker)

```python
def build_local_histogram(
    data_partition: DataPartition,
    feature_bins: dict,  # Precomputed bin edges
    node_instances: np.ndarray,  # Boolean mask for instances in this node
    n_features: int,
    n_bins: int
) -> Histogram:
    """
    Build local histogram on one worker for one tree node.
    
    Algorithm:
    1. Filter instances belonging to current node
    2. For each feature:
        a. Discretize feature values into bins
        b. Accumulate gradients and hessians per bin
    3. Return histogram
    """
    hist = Histogram(n_features, n_bins)
    
    # Get instances in this node
    node_mask = node_instances
    X_node = data_partition.X[node_mask]
    grads_node = data_partition.gradients[node_mask]
    hess_node = data_partition.hessians[node_mask]
    
    # Parallel histogram building across features
    def process_feature(feature_idx):
        feature_values = X_node[:, feature_idx]
        # Discretize into bins
        bin_indices = np.digitize(feature_values, feature_bins[feature_idx])
        
        # Accumulate into histogram
        for i, bin_idx in enumerate(bin_indices):
            hist.accumulate(feature_idx, bin_idx, grads_node[i], hess_node[i])
    
    # Use ThreadPoolExecutor for intra-node parallelism
    with ThreadPoolExecutor(max_workers=n_threads) as executor:
        executor.map(process_feature, range(n_features))
    
    return hist
```

#### 4.2.3 AllReduce Histogram Aggregation

```python
def aggregate_histograms(spark_context, local_histograms_rdd):
    """
    Aggregate histograms from all workers using reduce operation.
    
    This is essentially an AllReduce operation:
    - Each worker has a local histogram
    - Master aggregates all histograms by summing
    - Result is broadcast back to workers (if needed)
    """
    
    def merge_histograms(hist1: Histogram, hist2: Histogram) -> Histogram:
        result = Histogram(hist1.data.shape[0], hist1.data.shape[1])
        result.data = hist1.data + hist2.data
        return result
    
    # Reduce operation: sum all histograms
    global_histogram = local_histograms_rdd.reduce(merge_histograms)
    
    return global_histogram
```

#### 4.2.4 Best Split Finding

```python
def find_best_split(global_histogram: Histogram, lambda_reg: float = 1.0):
    """
    Find the best split point given aggregated histogram.
    
    For each feature and each bin threshold:
        - Calculate left and right gradient/hessian sums
        - Compute split gain using XGBoost formula
        - Track best split
    
    Split Gain Formula (XGBoost):
    Gain = 0.5 * [
        (G_L)² / (H_L + λ) + 
        (G_R)² / (H_R + λ) - 
        (G_L + G_R)² / (H_L + H_R + λ)
    ]
    """
    best_gain = -np.inf
    best_feature = None
    best_bin = None
    
    n_features, n_bins, _ = global_histogram.data.shape
    
    for feat_idx in range(n_features):
        # Cumulative sums for efficient computation
        G_cumsum = np.cumsum(global_histogram.data[feat_idx, :, 0])
        H_cumsum = np.cumsum(global_histogram.data[feat_idx, :, 1])
        
        G_total = G_cumsum[-1]
        H_total = H_cumsum[-1]
        
        for bin_idx in range(n_bins - 1):  # Don't split at last bin
            G_L = G_cumsum[bin_idx]
            H_L = H_cumsum[bin_idx]
            G_R = G_total - G_L
            H_R = H_total - H_L
            
            # XGBoost split gain formula
            gain = 0.5 * (
                (G_L ** 2) / (H_L + lambda_reg) +
                (G_R ** 2) / (H_R + lambda_reg) -
                (G_total ** 2) / (H_total + lambda_reg)
            )
            
            if gain > best_gain:
                best_gain = gain
                best_feature = feat_idx
                best_bin = bin_idx
    
    return {
        'feature': best_feature,
        'bin': best_bin,
        'gain': best_gain
    }
```

### 4.3 Communication Patterns

#### 4.3.1 Communication Operations

| Operation | Pattern | Data Size | Frequency | Optimization |
|-----------|---------|-----------|-----------|--------------|
| Model Broadcast | 1-to-N | ~1MB (model state) | Once per tree | Efficient broadcast tree |
| Histogram AllReduce | N-to-1-to-N | n_features × n_bins × 8 bytes | Per tree level | Ring AllReduce |
| Prediction Gather | N-to-1 | n_instances × 8 bytes | Once per tree | Lazy collection |
| Gradient Scatter | 1-to-N | Implicit (local compute) | Once per tree | No actual transfer |

#### 4.3.2 Communication Cost Analysis

**Per Tree Communication:**
```
Histogram Size = n_features × n_bins × 2 × 4 bytes (float32)
Example: 1000 features × 256 bins × 2 × 4 = 2 MB

For tree depth d, we need d histogram AllReduce operations:
Total per tree = d × 2 MB = 12 MB (for depth 6)

For 100 trees: ~1.2 GB total communication
```

**Network Bandwidth Requirements:**
```
For 10 Gbps network: 1.25 GB/s theoretical max
1.2 GB / (0.8 × 1.25 GB/s) = ~1.2 seconds for all communication
```

---

## 5. Implementation Phases

### Phase 1: Single-Node Baseline (Week 1)
**Goal:** Implement and validate sequential gradient boosting

1. Implement basic decision tree with exact split finding
2. Implement gradient boosting with MSE loss (regression)
3. Add support for classification (log loss)
4. Validate against scikit-learn and XGBoost on small datasets
5. Profile and identify computational hotspots

**Deliverables:**
- `baseline_gbm.py` - Sequential implementation
- Unit tests for correctness
- Profiling report

### Phase 2: Multi-Threaded Optimization (Week 1)
**Goal:** Add intra-node parallelism

1. Implement histogram-based split finding (quantile binning)
2. Add thread-level parallelism for histogram computation
3. Vectorize operations using NumPy
4. Benchmark single-node speedup vs. baseline

**Deliverables:**
- `optimized_gbm.py` - Multi-threaded implementation
- Speedup analysis (1, 2, 4, 8 threads)

### Phase 3: Distributed Implementation (Week 2-3)
**Goal:** Implement data-parallel distributed training

1. Set up Spark environment (local mode first)
2. Implement data partitioning and distribution
3. Implement distributed histogram computation
4. Implement histogram aggregation (AllReduce)
5. Integrate with tree building logic
6. Test on small cluster (2-4 nodes)

**Deliverables:**
- `distributed_gbm.py` - Spark-based implementation
- Integration tests
- Small-scale benchmarks

### Phase 4: Optimization and Scaling (Week 3-4)
**Goal:** Optimize communication and scale to larger clusters

1. Optimize histogram aggregation (consider compression)
2. Implement load balancing strategies
3. Add checkpointing for fault tolerance
4. Scale to 8, 16, 32 nodes
5. Profile and identify bottlenecks

**Deliverables:**
- Optimized implementation
- Scalability analysis
- Bottleneck report

### Phase 5: Testing and Evaluation (Week 4)
**Goal:** Comprehensive testing and performance evaluation

1. Prepare benchmark datasets
2. Correctness testing (compare with XGBoost)
3. Performance testing (speedup, communication cost)
4. Accuracy testing (compare model quality)
5. Generate plots and analysis

**Deliverables:**
- Complete test suite
- Performance report with plots
- Final implementation

---

## 6. Testing Strategy

### 6.1 Correctness Tests

1. **Small Dataset Exact Match:**
   - Train on tiny dataset (100 instances)
   - Compare predictions with sequential implementation
   - Verify tree structures are identical

2. **Gradient Check:**
   - Verify gradient and hessian computation
   - Compare with numerical gradients

3. **Histogram Verification:**
   - Verify histogram aggregation correctness
   - Check that distributed sum equals sequential sum

4. **Split Point Verification:**
   - Verify that best split found is optimal
   - Compare with brute-force search on small dataset

### 6.2 Performance Tests

1. **Speedup Measurement:**
   - Measure wall-clock time for different node counts
   - Calculate speedup and efficiency
   - Test on datasets of varying sizes

2. **Communication Profiling:**
   - Measure histogram transfer time
   - Measure broadcast overhead
   - Calculate communication percentage

3. **Scalability Tests:**
   - Strong scaling: Fixed dataset size, varying nodes
   - Weak scaling: Proportional dataset and node scaling

4. **Resource Utilization:**
   - Monitor CPU usage per node
   - Monitor memory usage
   - Monitor network bandwidth utilization

### 6.3 Model Quality Tests

1. **Accuracy Comparison:**
   - Compare test set accuracy with XGBoost
   - Verify <2% degradation target

2. **Convergence Analysis:**
   - Plot training/validation loss curves
   - Compare convergence rates

3. **Cross-Validation:**
   - 5-fold CV on benchmark datasets
   - Statistical significance testing

---

## 7. Expected Results

### 7.1 Performance Targets (Revised)

Based on realistic expectations and literature:

| Nodes (P) | Expected Speedup | Efficiency | Communication % |
|-----------|------------------|------------|-----------------|
| 2 | 1.7x | 85% | 8% |
| 4 | 3.2x | 80% | 12% |
| 8 | 6.0x | 75% | 15% |
| 16 | 10.4x | 65% | 20% |
| 32 | 17.6x | 55% | 25% |

### 7.2 Dataset Performance Estimates

**Synthetic Dataset (10M instances, 1000 features, 100 trees):**
- Sequential: ~120 minutes
- 8 nodes: ~20 minutes (6x speedup)
- 32 nodes: ~7 minutes (17x speedup)

**Communication Cost Breakdown:**
- Histogram AllReduce: 60% of communication time
- Model broadcast: 25% of communication time
- Prediction gathering: 15% of communication time

---

## 8. Risk Mitigation

### 8.1 Technical Risks

| Risk | Impact | Mitigation |
|------|--------|-----------|
| Communication overhead dominates | High | Implement histogram compression, reduce bins |
| Load imbalance | Medium | Dynamic task scheduling, work stealing |
| Memory constraints | Medium | Streaming data processing, gradient compression |
| Spark overhead | Medium | Profile and optimize Spark configuration |

### 8.2 Project Risks

| Risk | Impact | Mitigation |
|------|--------|-----------|
| Implementation complexity | High | Start simple, iterate incrementally |
| Limited cluster access | High | Use local Spark, Docker for development |
| Time constraints | High | Prioritize core functionality over optimizations |

---

## 9. Deliverables Checklist

### Code Deliverables:
- [ ] `baseline_gbm.py` - Sequential gradient boosting
- [ ] `distributed_gbm.py` - Distributed implementation
- [ ] `utils.py` - Helper functions (data loading, evaluation)
- [ ] `run_experiments.py` - Experiment orchestration script
- [ ] `tests/` - Test suite (pytest)
- [ ] `requirements.txt` - Python dependencies
- [ ] `README.md` - Setup and usage instructions

### Report Deliverables:
- [ ] Problem formulation (from Assignment 1 A2)
- [ ] Design document (this document)
- [ ] Implementation details
- [ ] Experimental results with plots:
  - Speedup curves
  - Strong/weak scaling plots
  - Communication cost analysis
  - Accuracy comparison
- [ ] Discussion of deviations from expectations
- [ ] Conclusions and future work

### GitHub Repository:
- [ ] Clean, organized code structure
- [ ] Comprehensive README
- [ ] Example notebooks demonstrating usage
- [ ] Documentation for key functions

---

## 10. Conclusion

This revised design provides a concrete implementation roadmap for the distributed gradient boosting system. By using Python, Spark, and a phased implementation approach, we balance development complexity with performance goals. The histogram-based algorithm with AllReduce communication forms the core of our distributed strategy, enabling efficient training on multi-node clusters while maintaining model quality.

Key implementation decisions prioritize:
1. **Simplicity**: Python for rapid development
2. **Proven frameworks**: Spark for reliability
3. **Incremental development**: Validate each phase before proceeding
4. **Realistic expectations**: Performance targets based on literature

Next steps: Begin Phase 1 implementation (single-node baseline) and validate correctness before moving to distributed implementation.

---

## References

1. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System
2. Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree
3. Apache Spark Documentation: https://spark.apache.org/docs/latest/
4. PySpark API Reference: https://spark.apache.org/docs/latest/api/python/
