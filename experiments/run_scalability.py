"""
Run scalability experiments with varying number of nodes/partitions.

This script tests strong scaling: fixed dataset size with increasing parallelism.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pickle
import argparse
import json
from pyspark.sql import SparkSession
from src.baseline_gbm import GradientBoostingMachine
from src.distributed_gbm import DistributedGBM
from src.utils import evaluate_regression, compute_speedup


def load_dataset(filename: str):
    """Load dataset from pickle file."""
    with open(filename, 'rb') as f:
        data = pickle.load(f)
    return data['X_train'], data['X_test'], data['y_train'], data['y_test']


def run_baseline(X_train, y_train, n_trees, max_depth, task):
    """Run baseline (sequential) experiment."""
    print("\n" + "="*60)
    print("Running BASELINE (Sequential) Experiment")
    print("="*60)
    
    gbm = GradientBoostingMachine(
        n_trees=n_trees,
        max_depth=max_depth,
        learning_rate=0.1,
        n_bins=256,
        loss='squared_error' if task == 'regression' else 'log_loss',
        verbose=1
    )
    
    import time
    start = time.time()
    gbm.fit(X_train, y_train)
    baseline_time = time.time() - start
    
    print(f"Baseline training time: {baseline_time:.2f}s")
    
    return baseline_time


def run_distributed_scaling(
    spark: SparkSession,
    X_train, y_train,
    n_trees: int,
    max_depth: int,
    partition_counts: list,
    task: str
):
    """Run distributed experiments with varying partition counts."""
    results = []
    
    for n_partitions in partition_counts:
        print("\n" + "="*60)
        print(f"Running DISTRIBUTED Experiment: {n_partitions} partitions")
        print("="*60)
        
        dgbm = DistributedGBM(
            spark=spark,
            n_trees=n_trees,
            max_depth=max_depth,
            learning_rate=0.1,
            n_bins=256,
            loss='squared_error' if task == 'regression' else 'log_loss',
            verbose=1
        )
        
        import time
        start = time.time()
        dgbm.fit(X_train, y_train, n_partitions=n_partitions)
        training_time = time.time() - start
        
        comm_stats = dgbm.get_communication_stats()
        
        result = {
            'n_partitions': n_partitions,
            'training_time': training_time,
            'avg_tree_time': np.mean(dgbm.training_history['tree_time']),
            'communication_time': comm_stats['total_comm_time'],
            'communication_percentage': comm_stats['comm_percentage']
        }
        
        results.append(result)
        
        print(f"Training time: {training_time:.2f}s")
        print(f"Communication: {comm_stats['total_comm_time']:.2f}s ({comm_stats['comm_percentage']:.1f}%)")
    
    return results


def analyze_scalability(baseline_time: float, distributed_results: list):
    """Analyze scalability metrics."""
    print("\n" + "="*60)
    print("SCALABILITY ANALYSIS")
    print("="*60)
    
    print(f"\nBaseline (sequential) time: {baseline_time:.2f}s")
    print("\nDistributed Results:")
    print(f"{'Partitions':<12} {'Time (s)':<12} {'Speedup':<12} {'Efficiency':<12} {'Comm %':<12}")
    print("-" * 60)
    
    analysis = []
    
    for result in distributed_results:
        n_parts = result['n_partitions']
        time = result['training_time']
        speedup = baseline_time / time if time > 0 else 0
        efficiency = (speedup / n_parts * 100) if n_parts > 0 else 0
        comm_pct = result['communication_percentage']
        
        print(f"{n_parts:<12} {time:<12.2f} {speedup:<12.2f} {efficiency:<12.1f}% {comm_pct:<12.1f}%")
        
        analysis.append({
            'n_partitions': n_parts,
            'training_time': time,
            'speedup': speedup,
            'efficiency': efficiency,
            'communication_percentage': comm_pct
        })
    
    return analysis


def main():
    parser = argparse.ArgumentParser(description='Run scalability experiments')
    parser.add_argument('--data', type=str, required=True, help='Dataset file')
    parser.add_argument('--task', type=str, default='regression', choices=['regression', 'classification'])
    parser.add_argument('--trees', type=int, default=100, help='Number of trees')
    parser.add_argument('--depth', type=int, default=6, help='Max tree depth')
    parser.add_argument('--partitions', type=str, default='2,4,8', help='Comma-separated partition counts')
    parser.add_argument('--master', type=str, default='local[*]', help='Spark master URL')
    parser.add_argument('--skip-baseline', action='store_true', help='Skip baseline experiment')
    parser.add_argument('--output', type=str, default='../results/metrics/scalability_results.json')
    
    args = parser.parse_args()
    
    # Parse partition counts
    partition_counts = [int(x.strip()) for x in args.partitions.split(',')]
    
    print("="*60)
    print("STRONG SCALING EXPERIMENT")
    print("="*60)
    print(f"Dataset: {args.data}")
    print(f"Trees: {args.trees}, Depth: {args.depth}")
    print(f"Partition counts: {partition_counts}")
    
    # Load dataset
    X_train, X_test, y_train, y_test = load_dataset(args.data)
    print(f"Dataset shape: {X_train.shape}")
    
    # Run baseline
    if not args.skip_baseline:
        baseline_time = run_baseline(X_train, y_train, args.trees, args.depth, args.task)
    else:
        print("\nSkipping baseline (using placeholder)")
        baseline_time = 100.0  # Placeholder
    
    # Initialize Spark
    print(f"\nInitializing Spark with master: {args.master}")
    spark = SparkSession.builder \
        .appName("ScalabilityExperiment") \
        .master(args.master) \
        .config("spark.driver.memory", "4g") \
        .config("spark.executor.memory", "4g") \
        .getOrCreate()
    
    try:
        # Run distributed experiments
        distributed_results = run_distributed_scaling(
            spark,
            X_train, y_train,
            args.trees,
            args.depth,
            partition_counts,
            args.task
        )
        
        # Analyze scalability
        analysis = analyze_scalability(baseline_time, distributed_results)
        
        # Save results
        full_results = {
            'baseline_time': baseline_time,
            'distributed_results': distributed_results,
            'scalability_analysis': analysis,
            'config': {
                'n_trees': args.trees,
                'max_depth': args.depth,
                'dataset_size': len(X_train),
                'n_features': X_train.shape[1]
            }
        }
        
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, 'w') as f:
            def convert(obj):
                if isinstance(obj, (np.integer, np.int64)):
                    return int(obj)
                elif isinstance(obj, (np.floating, np.float64)):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return obj
            
            json.dump(full_results, f, indent=2, default=convert)
        
        print(f"\nResults saved to {args.output}")
        
        # Summary
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        best_speedup = max(a['speedup'] for a in analysis)
        best_efficiency = max(a['efficiency'] for a in analysis)
        print(f"Best speedup: {best_speedup:.2f}x")
        print(f"Best efficiency: {best_efficiency:.1f}%")
        
    finally:
        spark.stop()


if __name__ == '__main__':
    main()
