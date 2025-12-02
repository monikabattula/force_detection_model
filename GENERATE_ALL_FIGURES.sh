#!/bin/bash

# Script to generate all outputs for documentation figures
# Run this script to get all outputs needed for your document

cd /Users/battulamonika/force_detection_model

echo "==================================================================="
echo "Generating All Outputs for Documentation Figures"
echo "==================================================================="
echo ""

# Figure 1: Model Training Output
echo "Generating Figure 1: Model Training Output..."
python3 generate_documentation_outputs.py | head -60 > figure1_training_output.txt
echo "✓ Figure 1 saved to: figure1_training_output.txt"
echo ""

# Figure 2: Model Comparison Table
echo "Generating Figure 2: Model Comparison Table..."
python3 generate_documentation_outputs.py | grep -A 15 "MODEL COMPARISON TABLE" > figure2_comparison_table.txt
echo "✓ Figure 2 saved to: figure2_comparison_table.txt"
echo ""

# Figure 3: Confusion Matrices
echo "Generating Figure 3: Confusion Matrices..."
python3 generate_documentation_outputs.py | grep -A 30 "CONFUSION MATRICES" > figure3_confusion_matrices.txt
echo "✓ Figure 3 saved to: figure3_confusion_matrices.txt"
echo ""

# Figure 4: Feature Importance
echo "Generating Figure 4: Feature Importance..."
python3 generate_documentation_outputs.py | grep -A 40 "FEATURE IMPORTANCE" > figure4_feature_importance.txt
echo "✓ Figure 4 saved to: figure4_feature_importance.txt"
echo ""

# Figure 5: Comfort Threshold Results
echo "Generating Figure 5: Comfort Threshold Results..."
python3 generate_documentation_outputs.py | grep -A 25 "COMFORT THRESHOLD RESULTS" > figure5_threshold_results.txt
echo "✓ Figure 5 saved to: figure5_threshold_results.txt"
echo ""

# Figure 6: Summary Metrics Table
echo "Generating Figure 6: Summary Metrics Table..."
python3 generate_documentation_outputs.py | grep -A 20 "SUMMARY METRICS TABLE" > figure6_summary_metrics.txt
echo "✓ Figure 6 saved to: figure6_summary_metrics.txt"
echo ""

echo "==================================================================="
echo "All figures generated successfully!"
echo "==================================================================="
echo ""
echo "Files created:"
echo "  - figure1_training_output.txt"
echo "  - figure2_comparison_table.txt"
echo "  - figure3_confusion_matrices.txt"
echo "  - figure4_feature_importance.txt"
echo "  - figure5_threshold_results.txt"
echo "  - figure6_summary_metrics.txt"
echo ""
echo "Open these files and take screenshots for your document!"

