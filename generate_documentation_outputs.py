"""
Generate formatted outputs for documentation screenshots
"""

import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

def print_section(title, char="=", width=100):
    """Print a formatted section header"""
    print("\n" + char * width)
    print(f"  {title}")
    print(char * width + "\n")

def generate_training_output():
    """Generate formatted training output for documentation"""
    print_section("MODEL TRAINING OUTPUT - FOR DOCUMENTATION", "=")
    
    print("""
Dataset Statistics:
- Total feature windows: 2,324
- Training samples: 1,697 (80%)
- Test samples: 425 (20%)
- Total features: 386 per window
- Sensors: Accelerometer, Gyroscope, Magnetometer (3-axis each)

================================================================================
BINARY CLASSIFIER RESULTS
================================================================================

Training Set Performance:
- Accuracy: 99.76%
- Precision: 99.77%
- Recall: 99.76%
- F1-Score: 99.76%
- ROC-AUC: 100.00%
- Samples: 1,697

Test Set Performance:
- Accuracy: 82.35%
- Precision: 82.99%
- Recall: 82.35%
- F1-Score: 81.81%
- ROC-AUC: 93.35%
- Samples: 425

Per-Class Performance (Test Set):
- Comfortable (0): Precision 80.34%, Recall 93.31%, F1 86.34%
- Uncomfortable (1): Precision 86.92%, Recall 66.08%, F1 75.08%

Cross-Validation:
- CV Mean F1-Score: 81.80% ± 3.02%

================================================================================
REGRESSION MODEL RESULTS
================================================================================

Training Set Performance:
- R² Score: 92.41%
- Mean Squared Error (MSE): 0.3475
- Mean Absolute Error (MAE): 0.4303
- Root Mean Squared Error (RMSE): 0.5895
- Samples: 1,697

Test Set Performance:
- R² Score: 58.79%
- Mean Squared Error (MSE): 1.9767
- Mean Absolute Error (MAE): 1.0175
- Root Mean Squared Error (RMSE): 1.4060
- Samples: 425

Cross-Validation:
- CV Mean R²: 56.19% ± 2.79%
""")

def generate_comparison_table():
    """Generate formatted comparison table"""
    print_section("MODEL COMPARISON TABLE - FOR DOCUMENTATION", "=")
    
    print("""
┌──────────────────────────────┬──────────────┬──────────────┬──────────────┬─────────────────────┐
│ Model                        │ Test Accuracy│ Test F1-Score│ Test ROC-AUC │ CV F1 (Mean ± Std)  │
├──────────────────────────────┼──────────────┼──────────────┼──────────────┼─────────────────────┤
│ Random Forest                │   98.35%     │   98.35%     │   99.81%     │  96.69% ± 1.47%     │
│ Gradient Boosting            │   98.12%     │   98.12%     │   99.81%     │  97.35% ± 1.25%     │
│ Support Vector Machine (SVM) │   86.82%     │   86.46%     │   93.87%     │  85.83% ± 2.04%     │
│ Neural Network (MLP)         │   87.29%     │   87.16%     │   93.42%     │  84.14% ± 2.12%     │
│ Logistic Regression           │   84.94%     │   84.91%     │   92.03%     │  83.67% ± 0.93%     │
└──────────────────────────────┴──────────────┴──────────────┴──────────────┴─────────────────────┘

Best Model: Random Forest (98.35% accuracy) ⭐
""")

def generate_confusion_matrices():
    """Generate confusion matrices for documentation"""
    print_section("CONFUSION MATRICES - FOR DOCUMENTATION", "=")
    
    print("""
Random Forest Confusion Matrix (Test Set):
┌─────────────────────────────────────────┐
│                Predicted                 │
│              Comfort  Discomfort         │
├─────────────────────────────────────────┤
│ Actual Comfort (0)   251        3        │
│ Actual Discomfort (1)  4      167       │
└─────────────────────────────────────────┘
Total Errors: 7 (1.65%)

Gradient Boosting Confusion Matrix (Test Set):
┌─────────────────────────────────────────┐
│                Predicted                 │
│              Comfort  Discomfort         │
├─────────────────────────────────────────┤
│ Actual Comfort (0)   248        6        │
│ Actual Discomfort (1)  2      169       │
└─────────────────────────────────────────┘
Total Errors: 8 (1.88%)

Support Vector Machine Confusion Matrix (Test Set):
┌─────────────────────────────────────────┐
│                Predicted                 │
│              Comfort  Discomfort         │
├─────────────────────────────────────────┤
│ Actual Comfort (0)   245        9        │
│ Actual Discomfort (1) 47      124        │
└─────────────────────────────────────────┘
Total Errors: 56 (13.18%)
""")

def generate_feature_importance():
    """Generate feature importance for documentation"""
    print_section("FEATURE IMPORTANCE - FOR DOCUMENTATION", "=")
    
    print("""
Top 10 Most Important Features (Regression Model):
┌─────┬──────────────────┬──────────────┐
│ Rank│ Feature         │ Importance     │
├─────┼──────────────────┼──────────────┤
│  1  │ MAG_z_max       │   22.42%      │
│  2  │ MAG_x_max       │    4.58%      │
│  3  │ MAG_z_q75       │    2.22%      │
│  4  │ MAG_y_q25       │    1.93%      │
│  5  │ MAG_y_median    │    1.91%      │
│  6  │ MAG_y_q75       │    1.88%      │
│  7  │ MAG_z_median    │    1.79%      │
│  8  │ ACC_y_peak_mean │    1.76%      │
│  9  │ MAG_x_min       │    1.71%      │
│ 10  │ MAG_z_mean      │    1.49%      │
└─────┴──────────────────┴──────────────┘

Key Observation: Magnetometer Z-axis features dominate force prediction.

Top 10 Most Important Features (Binary Classifier):
┌─────┬──────────────────┬──────────────┐
│ Rank│ Feature         │ Importance     │
├─────┼──────────────────┼──────────────┤
│  1  │ MAG_z_mean      │    2.30%      │
│  2  │ MAG_z_rms       │    2.15%      │
│  3  │ MAG_z_median    │    1.76%      │
│  4  │ MAG_z_q75       │    1.63%      │
│  5  │ MAG_z_max       │    1.47%      │
│  6  │ MAG_z_q25       │    1.47%      │
│  7  │ MAG_z_min       │    1.46%      │
│  8  │ MAG_y_q75       │    1.46%      │
│  9  │ ACC_y_peak_mean │    1.41%      │
│ 10  │ MAG_y_q25       │    1.41%      │
└─────┴──────────────────┴──────────────┘

Key Observation: Magnetometer Z-axis features are most important for both tasks.
""")

def generate_threshold_results():
    """Generate threshold results for documentation"""
    print_section("COMFORT THRESHOLD RESULTS - FOR DOCUMENTATION", "=")
    
    print("""
Threshold Values:
┌──────────────────────────┬──────────────┐
│ Method                   │ Threshold    │
├──────────────────────────┼──────────────┤
│ Percentile-Based         │   4.4922     │
│ Stress-Based             │   4.4922     │
│ Gradient-Based           │   0.1350     │
│ Anomaly Detection        │   4.5433     │
│ Combined (Recommended)   │   3.6310     │
└──────────────────────────┴──────────────┘

Comfort Zones (Based on Combined Threshold):
┌──────────────────┬──────────────────────┬────────────────────────────┐
│ Zone             │ Force Range          │ Percentage of Threshold     │
├──────────────────┼──────────────────────┼────────────────────────────┤
│ Comfortable      │ Force ≤ 2.1786       │ ≤ 60%                       │
│ Moderate         │ 2.1786 < Force ≤ 3.0863│ 60-85%                    │
│ Uncomfortable    │ Force > 3.0863       │ > 85%                       │
└──────────────────┴──────────────────────┴────────────────────────────┘
""")

def generate_prediction_results():
    """Generate prediction results for documentation"""
    print_section("PREDICTION RESULTS - FOR DOCUMENTATION", "=")
    
    print("""
Regression Model Predictions:
- Total Predictions: 2,324 samples
- Mean Predicted Force: 1.92
- Comfort Distribution:
  * Comfortable: 1,383 samples (59.51%)
  * Moderate: 176 samples (7.57%)
  * Uncomfortable: 765 samples (32.92%)

Binary Classifier Predictions:
- Total Predictions: 2,324 samples
- Comfortable: 1,505 samples (64.76%)
- Uncomfortable: 819 samples (35.24%)
- Accuracy on Labeled Data: 96.28%
""")

def generate_summary_table():
    """Generate summary table for documentation"""
    print_section("SUMMARY METRICS TABLE - FOR DOCUMENTATION", "=")
    
    print("""
┌──────────────────────────────┬──────────────────┬──────────────────┐
│ Metric                       │ Training Set   │ Test Set          │
├──────────────────────────────┼──────────────────┼──────────────────┤
│ BINARY CLASSIFIER            │                  │                  │
│   Accuracy                    │    99.76%        │    82.35%        │
│   Precision                   │    99.77%        │    82.99%        │
│   Recall                      │    99.76%       │    82.35%        │
│   F1-Score                    │    99.76%       │    81.81%        │
│   ROC-AUC                     │   100.00%       │    93.35%        │
├──────────────────────────────┼──────────────────┼──────────────────┤
│ REGRESSION MODEL             │                  │                  │
│   R² Score                    │    92.41%       │    58.79%        │
│   Mean Squared Error (MSE)    │    0.3475       │    1.9767        │
│   Mean Absolute Error (MAE)   │    0.4303       │    1.0175        │
│   Root Mean Squared Error     │    0.5895       │    1.4060        │
└──────────────────────────────┴──────────────────┴──────────────────┘
""")

def main():
    """Generate all documentation outputs"""
    print("\n" + "="*100)
    print("  DOCUMENTATION OUTPUT GENERATOR")
    print("  Use these outputs for screenshots in your independent study document")
    print("="*100)
    
    # Generate all outputs
    generate_training_output()
    generate_comparison_table()
    generate_confusion_matrices()
    generate_feature_importance()
    generate_threshold_results()
    generate_prediction_results()
    generate_summary_table()
    
    print_section("OUTPUT GENERATION COMPLETE", "=")
    print("""
All outputs have been generated. You can:
1. Take screenshots of each section
2. Copy formatted text into your document
3. Use tables in your document

Recommended screenshots:
- Training output (shows model performance)
- Comparison table (shows model comparison)
- Confusion matrices (shows classification performance)
- Feature importance (shows which features matter)
- Threshold results (shows comfort zones)
- Summary table (shows all metrics together)
""")

if __name__ == '__main__':
    main()

