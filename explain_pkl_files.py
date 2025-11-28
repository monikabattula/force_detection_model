"""
Explanation and Demo: What are .pkl files and how to use them

.pkl files are Python "pickle" files - they contain serialized Python objects.
In this case, they contain trained machine learning models that you can load
and use to make predictions on new data.
"""

import joblib
import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 80)
print("UNDERSTANDING .PKL FILES")
print("=" * 80)
print()

print("What is a .pkl file?")
print("-" * 80)
print("""
.pkl stands for "pickle" - it's Python's way of saving objects to disk.

Think of it like this:
- When you train a model, it learns patterns from your data
- Training takes time and computational resources
- Instead of retraining every time, you SAVE the trained model to a .pkl file
- Later, you can LOAD the .pkl file to use the trained model instantly

A .pkl file contains:
- The trained model (with all its learned parameters)
- The feature scaler (used to normalize data)
- Feature names (to know which columns to use)
- Any other configuration needed to make predictions
""")
print()

print("Your .pkl Files:")
print("-" * 80)
results_dir = Path("results")

# Check what files exist
pkl_files = {
    "comfort_classifier.pkl": "Binary classifier (0=Comfortable, 1=Uncomfortable)",
    "force_detection_model.pkl": "Regression model (predicts force values)"
}

for filename, description in pkl_files.items():
    filepath = results_dir / filename
    if filepath.exists():
        size_mb = filepath.stat().st_size / (1024 * 1024)
        print(f"✓ {filename}")
        print(f"  Description: {description}")
        print(f"  Size: {size_mb:.2f} MB")
        print(f"  Location: {filepath}")
        print()
    else:
        print(f"✗ {filename} - Not found")
        print()

print("=" * 80)
print("HOW TO USE .PKL FILES")
print("=" * 80)
print()

# Try to load and inspect the models
try:
    print("1. Loading comfort_classifier.pkl...")
    print("-" * 80)
    classifier_path = results_dir / "comfort_classifier.pkl"
    
    if classifier_path.exists():
        classifier = joblib.load(classifier_path)
        print(f"✓ Successfully loaded!")
        print(f"  Model type: {type(classifier.model).__name__}")
        print(f"  Comfort threshold: {classifier.comfort_threshold:.4f}")
        print(f"  Number of features: {len(classifier.feature_names) if classifier.feature_names else 'Unknown'}")
        print()
        
        print("   What this model does:")
        print("   - Takes IMU sensor features as input")
        print("   - Outputs: 0 (Comfortable) or 1 (Uncomfortable)")
        print("   - Uses threshold: {:.4f} to determine comfort level".format(classifier.comfort_threshold))
        print()
    else:
        print("✗ File not found")
        print()
        
except Exception as e:
    print(f"✗ Error loading: {e}")
    print()

try:
    print("2. Loading force_detection_model.pkl...")
    print("-" * 80)
    model_path = results_dir / "force_detection_model.pkl"
    
    if model_path.exists():
        model = joblib.load(model_path)
        print(f"✓ Successfully loaded!")
        print(f"  Model type: {type(model.model).__name__}")
        print(f"  Number of features: {len(model.feature_names) if model.feature_names else 'Unknown'}")
        print()
        
        print("   What this model does:")
        print("   - Takes IMU sensor features as input")
        print("   - Outputs: Predicted force value (continuous number)")
        print("   - Can predict force magnitude based on sensor readings")
        print()
    else:
        print("✗ File not found")
        print()
        
except Exception as e:
    print(f"✗ Error loading: {e}")
    print()

print("=" * 80)
print("EXAMPLE: How to Use These Models")
print("=" * 80)
print()

example_code = '''
# Example 1: Load and use the comfort classifier
import joblib
import pandas as pd

# Load the trained model
classifier = joblib.load('results/comfort_classifier.pkl')

# Load your new data (must have the same features as training data)
new_data = pd.read_csv('your_new_imu_data.csv')

# Make predictions
predictions = classifier.predict(new_data)
# Returns: array([0, 0, 1, 0, 1, ...]) where 0=Comfortable, 1=Uncomfortable

# Get probabilities
probabilities = classifier.predict_proba(new_data)
# Returns: array([[0.95, 0.05], [0.87, 0.13], ...])
# First number = probability of Comfortable
# Second number = probability of Uncomfortable


# Example 2: Load and use the force detection model
model = joblib.load('results/force_detection_model.pkl')

# Make predictions
force_predictions = model.predict(new_data)
# Returns: array([0.5, 1.2, 3.4, ...]) - predicted force values
'''

print(example_code)
print()

print("=" * 80)
print("KEY POINTS")
print("=" * 80)
print("""
1. .pkl files = Saved trained models (no need to retrain!)

2. Two types of models you have:
   - comfort_classifier.pkl → Binary classification (Comfortable/Uncomfortable)
   - force_detection_model.pkl → Regression (predicts force values)

3. To use them:
   - Load with: joblib.load('path/to/file.pkl')
   - Make predictions: model.predict(new_data)
   - The new data must have the same features as training data

4. Benefits:
   - Fast: No need to retrain (saves hours/days of computation)
   - Portable: Share models with others
   - Reproducible: Same model, same predictions

5. File sizes:
   - These files are large (2-4 MB) because they contain:
     * The entire trained model (all decision trees)
     * Preprocessing steps (scalers, feature names)
     * Configuration settings
""")
print()

print("=" * 80)
print("SUMMARY")
print("=" * 80)
print("""
.pkl files are your trained models saved to disk.
Instead of training from scratch every time, you:
1. Train once → Save to .pkl
2. Load .pkl → Use for predictions

Think of it like saving a document:
- Training = Writing the document
- .pkl file = The saved document
- Loading = Opening the document to read it
""")
print()

