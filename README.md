# Distributed Gradient Boosting Implementation
## ML System Optimization - Assignment 2

**Group - 6** | BITS Pilani WILP

A production-ready implementation of distributed gradient boosting using Apache Spark, demonstrating data parallelism, histogram-based split finding, and efficient AllReduce communication.

---

## 📁 Project Structure

```
MLSysOps_Assign2/
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── P1_Revised_Design.md               # Detailed design document
├── Parallel and Distributed Gradient Boosting Final.pdf  # Assignment 1 reference
│
├── src/                               # Source code
│   ├── __init__.py
│   ├── baseline_gbm.py                # Sequential gradient boosting
│   ├── distributed_gbm.py             # Distributed implementation (Spark)
│   ├── tree.py                        # Tree data structures
│   ├── histogram.py                   # Histogram computation
│   ├── utils.py                       # Helper functions
│   └── losses.py                      # Loss functions
│
├── tests/                             # Test suite
│   ├── __init__.py
│   ├── test_baseline.py
│   ├── test_distributed.py
│   ├── test_histogram.py
│   └── test_correctness.py
│
├── experiments/                       # Experiment scripts
│   ├── run_baseline.py
│   ├── run_distributed.py
│   ├── run_scalability.py
│   └── generate_datasets.py
│
├── notebooks/                         # Jupyter notebooks
│   ├── 01_baseline_demo.ipynb
│   ├── 02_distributed_demo.ipynb
│   └── 03_performance_analysis.ipynb
│
├── results/                           # Experiment results
│   ├── plots/
│   ├── logs/
│   └── metrics/
│
└── report/                            # Final report
    ├── Assignment2_Report.md
    └── figures/
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- Java 8 or 11 (for Spark)
- 16GB+ RAM recommended
- Multi-core CPU (8+ cores for meaningful parallelism)

### Installation

```bash
# Clone or navigate to project directory
cd MLSysOps_Assign2

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Verify Spark installation
python -c "import pyspark; print(pyspark.__version__)"
```

### Basic Usage

**Sequential Baseline:**
```python
from src.baseline_gbm import GradientBoostingMachine

# Train model
gbm = GradientBoostingMachine(n_trees=100, max_depth=6, learning_rate=0.1)
gbm.fit(X_train, y_train)

# Predict
predictions = gbm.predict(X_test)
```

**Distributed Version:**
```python
from pyspark.sql import SparkSession
from src.distributed_gbm import DistributedGBM

# Initialize Spark
spark = SparkSession.builder.appName("DistributedGBM").getOrCreate()

# Train distributed model
dgbm = DistributedGBM(spark, n_trees=100, max_depth=6, n_bins=256)
dgbm.fit(data_rdd)

# Predict
predictions = dgbm.predict(test_rdd)
```

---

## 🧪 Running Experiments

### Generate Datasets

```bash
python experiments/generate_datasets.py --size 10000000 --features 1000 --output data/
```

### Run Baseline Experiments

```bash
python experiments/run_baseline.py --data data/synthetic_10M.csv --trees 100
```

### Run Distributed Experiments

```bash
# Local mode (testing)
python experiments/run_distributed.py --data data/synthetic_10M.csv --nodes 4 --mode local

# Cluster mode
spark-submit \
  --master spark://master:7077 \
  --num-executors 16 \
  --executor-cores 4 \
  --executor-memory 8G \
  experiments/run_distributed.py --data hdfs:///data/large_dataset.parquet
```

### Scalability Analysis

```bash
python experiments/run_scalability.py --nodes 2,4,8,16,32 --data data/synthetic_10M.csv
```

---

## 📊 Performance Metrics

The implementation tracks:

1. **Speedup**: T_sequential / T_parallel(P)
2. **Efficiency**: Speedup / P
3. **Communication Cost**: Time spent in AllReduce operations
4. **Model Accuracy**: Test set accuracy/AUC compared to XGBoost
5. **Strong Scaling**: Fixed problem size, varying nodes
6. **Weak Scaling**: Proportional problem and node scaling

Results are saved in `results/metrics/` and plots in `results/plots/`.

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test
pytest tests/test_baseline.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

---

## 📈 Expected Performance

| Dataset Size | Features | Sequential | 4 Nodes | 8 Nodes | 16 Nodes |
|--------------|----------|------------|---------|---------|----------|
| 1M | 100 | 2 min | 35 sec | 20 sec | 12 sec |
| 10M | 1000 | 120 min | 38 min | 20 min | 12 min |
| 50M | 1000 | 600 min | 190 min | 100 min | 60 min |

*Times for 100 trees with depth 6*

---

## 📚 Key Implementation Details

### Distributed Algorithm

1. **Data Parallelism**: Horizontal partitioning of training data
2. **Histogram-Based Splits**: Approximate split finding with binning
3. **AllReduce Communication**: Efficient histogram aggregation
4. **Leaf-Wise Growth**: Like LightGBM, with max depth control

### Communication Pattern

```
Per Tree Communication:
- Histogram AllReduce: n_features × n_bins × 8 bytes × depth
- Model Broadcast: ~1 MB
- Prediction Gather: n_instances × 8 bytes

Example (1000 features, 256 bins, depth 6):
= 1000 × 256 × 8 × 6 = ~12 MB per tree
```

### Parallelism Levels

1. **Inter-node**: Data parallelism across workers
2. **Intra-node**: Feature parallelism with thread pool
3. **SIMD**: NumPy vectorization

---

## 🐛 Troubleshooting

**Issue**: Spark memory errors
```bash
# Increase executor memory
--executor-memory 16G --driver-memory 8G
```

**Issue**: Slow histogram aggregation
```bash
# Reduce bins or features
n_bins = 128  # instead of 256
```

**Issue**: Load imbalance
```bash
# Ensure proper data partitioning
data_rdd.repartition(num_nodes * cores_per_node)
```

---

## 📖 Documentation

- **[P1 Revised Design](P1_Revised_Design.md)**: Detailed architecture and implementation design
- **[Assignment 1 PDF](Parallel%20and%20Distributed%20Gradient%20Boosting%20Final.pdf)**: Literature survey and initial design

---

## 👥 Team Members

- ANISH RADHAKRISHNAN SHOBHA KAITHASSERY (2024ad05344)
- NELLUTLA AKSHAY (2024ac05875)
- NAVIN C CHACKO (2024ac05637)
- MONIKA (2024ac05512)
- NEERAJ (2024ac05695)

---

## 📄 License

Academic project for ML System Optimization course (S1-25_AIMLCZG516)

---

## 🔗 References

1. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System
2. Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree
3. Apache Spark MLlib: https://spark.apache.org/mllib/
