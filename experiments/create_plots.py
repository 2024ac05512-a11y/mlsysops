"""
Generate analysis plots for the report.
"""

import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11

# Create output directory
os.makedirs('results/plots', exist_ok=True)

print("="*60)
print("Generating Analysis Plots")
print("="*60)

# Load results
try:
    with open('results/metrics/xgboost_comparison.json') as f:
        comparison = json.load(f)
    
    baseline = comparison['baseline']
    xgboost = comparison['xgboost']
    comp = comparison['comparison']
    
    # Plot 1: Accuracy Comparison
    print("\n1. Creating accuracy comparison plot...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # R² comparison
    methods = ['Your\nImplementation', 'XGBoost']
    r2_scores = [baseline['r2'], xgboost['r2']]
    colors = ['#3498db', '#e74c3c']
    
    bars1 = ax1.bar(methods, r2_scores, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.4f}',
                ha='center', va='bottom', fontsize=13, fontweight='bold')
    
    ax1.set_ylabel('R² Score', fontsize=13, fontweight='bold')
    ax1.set_title('Model Accuracy (R² Score)', fontsize=14, fontweight='bold')
    ax1.set_ylim(0.7, 0.8)
    ax1.grid(axis='y', alpha=0.3)
    ax1.axhline(y=0.75, color='gray', linestyle='--', alpha=0.5, label='Good threshold')
    
    # RMSE comparison
    rmse_scores = [baseline['rmse'], xgboost['rmse']]
    bars2 = ax2.bar(methods, rmse_scores, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{height:.2f}',
                ha='center', va='bottom', fontsize=13, fontweight='bold')
    
    ax2.set_ylabel('RMSE (Lower is Better)', fontsize=13, fontweight='bold')
    ax2.set_title('Prediction Error (RMSE)', fontsize=14, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    
    plt.suptitle('Accuracy Comparison: Your Implementation vs XGBoost\n(Medium Dataset: 80K samples, 100 features)',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('results/plots/accuracy_comparison.png', dpi=300, bbox_inches='tight')
    print("   ✓ Saved: results/plots/accuracy_comparison.png")
    plt.close()
    
    # Plot 2: Training Time Analysis (log scale)
    print("\n2. Creating training time comparison plot...")
    fig, ax = plt.subplots(figsize=(10, 7))
    
    times_seconds = [baseline['time'], xgboost['time']]
    times_minutes = [t/60 for t in times_seconds]
    
    bars = ax.bar(methods, times_minutes, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    
    # Add value labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        if height > 60:  # Show in hours for large values
            label = f'{height/60:.1f} hours\n({height:.0f} min)'
        elif height > 1:
            label = f'{height:.1f} min\n({times_seconds[i]:.1f}s)'
        else:
            label = f'{times_seconds[i]:.2f}s'
        
        ax.text(bar.get_x() + bar.get_width()/2., height,
                label,
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_ylabel('Training Time (minutes)', fontsize=13, fontweight='bold')
    ax.set_title('Training Time Comparison\n(Medium Dataset: 100 trees, depth 6, histogram-based)',
                 fontsize=14, fontweight='bold')
    ax.set_yscale('log')  # Log scale to show both values
    ax.grid(axis='y', alpha=0.3, which='both')
    
    # Add speedup annotation
    speedup = comp['speedup_xgb']
    ax.text(0.5, 0.95, f'XGBoost is {speedup:.0f}x faster\n(Highly optimized C++ vs Python)',
            transform=ax.transAxes, ha='center', va='top',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5),
            fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('results/plots/training_time_comparison.png', dpi=300, bbox_inches='tight')
    print("   ✓ Saved: results/plots/training_time_comparison.png")
    plt.close()
    
    # Plot 3: Metrics Summary Table
    print("\n3. Creating metrics summary table...")
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('tight')
    ax.axis('off')
    
    table_data = [
        ['Metric', 'Your Implementation', 'XGBoost', 'Difference'],
        ['Training Time', f'{baseline["time"]/60:.1f} min', f'{xgboost["time"]:.2f} sec', 
         f'{comp["speedup_xgb"]:.0f}x faster'],
        ['RMSE', f'{baseline["rmse"]:.2f}', f'{xgboost["rmse"]:.2f}', 
         f'{comp["rmse_diff"]:.2f} ({comp["rmse_diff_pct"]:.2f}%)'],
        ['R² Score', f'{baseline["r2"]:.4f}', f'{xgboost["r2"]:.4f}', 
         f'{comp["r2_diff"]:.4f} ({comp["r2_diff_pct"]:.2f}%)'],
        ['MAE', f'{baseline["mae"]:.2f}', f'{xgboost["mae"]:.2f}', 
         f'{abs(baseline["mae"] - xgboost["mae"]):.2f}'],
    ]
    
    table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                     colWidths=[0.25, 0.25, 0.25, 0.25])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.5)
    
    # Style header row
    for i in range(4):
        cell = table[(0, i)]
        cell.set_facecolor('#3498db')
        cell.set_text_props(weight='bold', color='white')
    
    # Style data rows
    for i in range(1, 5):
        for j in range(4):
            cell = table[(i, j)]
            if i % 2 == 0:
                cell.set_facecolor('#ecf0f1')
    
    plt.title('Performance Comparison Summary\n(Medium Dataset: 80,000 samples, 100 features, 100 trees)',
              fontsize=14, fontweight='bold', pad=20)
    plt.savefig('results/plots/metrics_summary_table.png', dpi=300, bbox_inches='tight')
    print("   ✓ Saved: results/plots/metrics_summary_table.png")
    plt.close()
    
    # Plot 4: Accuracy vs Training Time Trade-off
    print("\n4. Creating accuracy-time trade-off plot...")
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Plot points
    ax.scatter([baseline['time']/60], [baseline['r2']], s=300, color='#3498db', 
               alpha=0.7, edgecolor='black', linewidth=2, label='Your Implementation', zorder=3)
    ax.scatter([xgboost['time']/60], [xgboost['r2']], s=300, color='#e74c3c', 
               alpha=0.7, edgecolor='black', linewidth=2, label='XGBoost', zorder=3)
    
    # Add annotations
    ax.annotate('Your Implementation\n(Python, educational)',
                xy=(baseline['time']/60, baseline['r2']),
                xytext=(baseline['time']/60 * 0.5, baseline['r2'] - 0.002),
                ha='center', fontsize=11, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='#3498db', alpha=0.3),
                arrowprops=dict(arrowstyle='->', lw=2))
    
    ax.annotate('XGBoost\n(C++, production-optimized)',
                xy=(xgboost['time']/60, xgboost['r2']),
                xytext=(xgboost['time']/60 * 50, xgboost['r2'] + 0.002),
                ha='center', fontsize=11, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='#e74c3c', alpha=0.3),
                arrowprops=dict(arrowstyle='->', lw=2))
    
    ax.set_xlabel('Training Time (minutes, log scale)', fontsize=13, fontweight='bold')
    ax.set_ylabel('R² Score', fontsize=13, fontweight='bold')
    ax.set_title('Accuracy vs Training Time Trade-off\n(Both achieve similar accuracy; XGBoost is faster due to C++ optimization)',
                 fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(fontsize=12, loc='lower right')
    ax.set_ylim(0.745, 0.752)
    
    plt.tight_layout()
    plt.savefig('results/plots/accuracy_time_tradeoff.png', dpi=300, bbox_inches='tight')
    print("   ✓ Saved: results/plots/accuracy_time_tradeoff.png")
    plt.close()
    
    print("\n" + "="*60)
    print("✅ All plots generated successfully!")
    print("="*60)
    print("\nGenerated plots:")
    print("  1. accuracy_comparison.png - R² and RMSE comparison")
    print("  2. training_time_comparison.png - Time comparison (log scale)")
    print("  3. metrics_summary_table.png - Complete metrics table")
    print("  4. accuracy_time_tradeoff.png - Accuracy vs time visualization")
    print("\nLocation: results/plots/")
    
except FileNotFoundError as e:
    print(f"\n❌ Error: Could not find comparison results file.")
    print(f"   {e}")
    print("\n   Run the XGBoost comparison first:")
    print("   python experiments/compare_xgboost.py")
except Exception as e:
    print(f"\n❌ Error generating plots: {e}")
    import traceback
    traceback.print_exc()
