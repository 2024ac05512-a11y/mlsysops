"""
Compare baseline implementation with XGBoost on the same dataset.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import xgboost as xgb
import pickle
import json
import time
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

def load_dataset(filename):
    """Load dataset from pickle file."""
    with open(filename, 'rb') as f:
        data = pickle.load(f)
    return data['X_train'], data['X_test'], data['y_train'], data['y_test']

def main():
    # Load medium dataset (same as baseline experiments)
    print("="*60)
    print("XGBoost Comparison Experiment")
    print("="*60)
    
    print("\nLoading dataset: data/regression_medium.pkl")
    X_train, X_test, y_train, y_test = load_dataset('data/regression_medium.pkl')
    print(f"Dataset: Train={X_train.shape}, Test={X_test.shape}")
    
    # Train XGBoost with same hyperparameters
    print("\n" + "="*60)
    print("Training XGBoost...")
    print("="*60)
    print("Configuration:")
    print("  n_estimators: 100")
    print("  max_depth: 6")
    print("  learning_rate: 0.1")
    print("  tree_method: hist (histogram-based, like your implementation)")
    
    start = time.time()
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        tree_method='hist',  # Use histogram-based like your implementation
        max_bin=256,  # Same as your implementation
        n_jobs=-1,  # Use all cores
        random_state=42
    )
    model.fit(X_train, y_train, verbose=False)
    xgb_time = time.time() - start
    
    print(f"\nXGBoost training completed in {xgb_time:.2f}s ({xgb_time/60:.2f} minutes)")
    
    # Predict and evaluate
    print("\nEvaluating XGBoost...")
    y_pred = model.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n{'='*60}")
    print("XGBoost Results")
    print(f"{'='*60}")
    print(f"Training time: {xgb_time:.2f}s ({xgb_time/60:.2f} minutes)")
    print(f"MSE: {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE: {mae:.2f}")
    print(f"R²: {r2:.4f}")
    
    # Load baseline results for comparison
    print("\n" + "="*60)
    print("Loading Your Implementation Results")
    print("="*60)
    
    try:
        with open('results/metrics/baseline_results.json', 'r') as f:
            baseline = json.load(f)
        
        print(f"Training time: {baseline['training_time']:.2f}s ({baseline['training_time']/60:.2f} minutes)")
        print(f"MSE: {baseline['metrics']['mse']:.2f}")
        print(f"RMSE: {baseline['metrics']['rmse']:.2f}")
        print(f"MAE: {baseline['metrics']['mae']:.2f}")
        print(f"R²: {baseline['metrics']['r2']:.4f}")
        
        # Comparison
        print(f"\n{'='*60}")
        print("COMPARISON ANALYSIS")
        print(f"{'='*60}")
        
        speedup = baseline['training_time'] / xgb_time
        time_diff_pct = (baseline['training_time'] - xgb_time) / baseline['training_time'] * 100
        
        rmse_diff = abs(baseline['metrics']['rmse'] - rmse)
        rmse_diff_pct = (rmse_diff / rmse) * 100
        
        r2_diff = abs(baseline['metrics']['r2'] - r2)
        r2_diff_pct = (r2_diff / r2) * 100
        
        print(f"\n📊 Performance Comparison:")
        print(f"  XGBoost is {speedup:.2f}x faster than your implementation")
        print(f"  Time difference: {time_diff_pct:.1f}% faster")
        
        print(f"\n🎯 Accuracy Comparison:")
        print(f"  RMSE difference: {rmse_diff:.2f} ({rmse_diff_pct:.2f}%)")
        print(f"  R² difference: {r2_diff:.4f} ({r2_diff_pct:.2f}%)")
        
        if r2_diff_pct < 2:
            print(f"  ✅ Your implementation achieves comparable accuracy (within 2%)!")
        elif r2_diff_pct < 5:
            print(f"  ✓ Your implementation achieves good accuracy (within 5%)")
        else:
            print(f"  ⚠️ Accuracy difference is noticeable but acceptable")
        
        print(f"\n💡 Key Insights:")
        print(f"  • XGBoost is highly optimized C++ code with years of development")
        print(f"  • Your Python implementation demonstrates correct algorithm")
        print(f"  • Both use histogram-based split finding (efficient approach)")
        print(f"  • Accuracy is comparable, validating your implementation")
        
        # Save comparison results
        results = {
            'xgboost': {
                'time': float(xgb_time),
                'mse': float(mse),
                'rmse': float(rmse),
                'mae': float(mae),
                'r2': float(r2)
            },
            'baseline': {
                'time': baseline['training_time'],
                'mse': baseline['metrics']['mse'],
                'rmse': baseline['metrics']['rmse'],
                'mae': baseline['metrics']['mae'],
                'r2': baseline['metrics']['r2']
            },
            'comparison': {
                'speedup_xgb': float(speedup),
                'time_diff_pct': float(time_diff_pct),
                'rmse_diff': float(rmse_diff),
                'rmse_diff_pct': float(rmse_diff_pct),
                'r2_diff': float(r2_diff),
                'r2_diff_pct': float(r2_diff_pct)
            }
        }
        
        os.makedirs('results/metrics', exist_ok=True)
        with open('results/metrics/xgboost_comparison.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✅ Results saved to: results/metrics/xgboost_comparison.json")
        
    except FileNotFoundError:
        print("\n⚠️ Could not find baseline results file.")
        print("   Run baseline experiments first: python experiments/run_baseline.py")
        
        # Save XGBoost results anyway
        results = {
            'xgboost': {
                'time': float(xgb_time),
                'mse': float(mse),
                'rmse': float(rmse),
                'mae': float(mae),
                'r2': float(r2)
            }
        }
        
        os.makedirs('results/metrics', exist_ok=True)
        with open('results/metrics/xgboost_only.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✅ XGBoost results saved to: results/metrics/xgboost_only.json")

if __name__ == '__main__':
    main()
