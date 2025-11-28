"""
Practical Demo: How to use your .pkl model files
"""

import joblib
import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 80)
print("PRACTICAL DEMO: Using Your .pkl Model Files")
print("=" * 80)
print()

results_dir = Path("results")

# Try to load the models
print("Step 1: Loading the models...")
print("-" * 80)

try:
    # Load comfort classifier
    classifier_path = results_dir / "comfort_classifier.pkl"
    if classifier_path.exists():
        classifier = joblib.load(classifier_path)
        print(f"✓ Loaded: comfort_classifier.pkl")
        print(f"  File size: {classifier_path.stat().st_size / (1024*1024):.2f} MB")
        
        # Check what type of object it is
        print(f"  Object type: {type(classifier)}")
        
        # Try to access attributes
        if hasattr(classifier, 'comfort_threshold'):
            print(f"  Comfort threshold: {classifier.comfort_threshold:.4f}")
        if hasattr(classifier, 'feature_names') and classifier.feature_names:
            print(f"  Number of features: {len(classifier.feature_names)}")
        print()
    else:
        print("✗ comfort_classifier.pkl not found")
        print()
except Exception as e:
    print(f"✗ Error: {e}")
    print()

try:
    # Load force detection model
    model_path = results_dir / "force_detection_model.pkl"
    if model_path.exists():
        model = joblib.load(model_path)
        print(f"✓ Loaded: force_detection_model.pkl")
        print(f"  File size: {model_path.stat().st_size / (1024*1024):.2f} MB")
        print(f"  Object type: {type(model)}")
        
        if hasattr(model, 'feature_names') and model.feature_names:
            print(f"  Number of features: {len(model.feature_names)}")
        print()
    else:
        print("✗ force_detection_model.pkl not found")
        print()
except Exception as e:
    print(f"✗ Error: {e}")
    print()

print("=" * 80)
print("Step 2: Understanding What's Inside")
print("=" * 80)
print()

print("""
A .pkl file contains a SERIALIZED Python object. This means:

1. The entire trained model is saved:
   - All the decision trees (Random Forest)
   - All learned parameters and weights
   - The feature scaler (StandardScaler)
   - Feature names and configuration

2. When you load it with joblib.load():
   - You get back the EXACT same object
   - It's ready to use immediately
   - No retraining needed!

3. Think of it like:
   - Training = Learning to ride a bike (takes time)
   - .pkl file = A video recording of you riding
   - Loading = Playing the video (instant!)
""")
print()

print("=" * 80)
print("Step 3: How to Use These Models (Code Example)")
print("=" * 80)
print()

example = '''
# ============================================================
# EXAMPLE 1: Using the Comfort Classifier
# ============================================================

import joblib
import pandas as pd

# 1. Load the trained model
classifier = joblib.load('results/comfort_classifier.pkl')

# 2. Prepare your new data (must have same features as training)
#    For example, if you have new IMU sensor data:
new_data = pd.read_csv('new_imu_measurements.csv')

# 3. Make predictions
predictions = classifier.predict(new_data)
# Output: [0, 0, 1, 0, 1, ...]
#         0 = Comfortable
#         1 = Uncomfortable

# 4. Get probability scores
probabilities = classifier.predict_proba(new_data)
# Output: [[0.95, 0.05], [0.87, 0.13], ...]
#         [prob_comfortable, prob_uncomfortable]

# 5. Interpret results
for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
    comfort_level = "Comfortable" if pred == 0 else "Uncomfortable"
    print(f"Sample {i}: {comfort_level} (confidence: {prob[pred]:.2%})")


# ============================================================
# EXAMPLE 2: Using the Force Detection Model
# ============================================================

# 1. Load the trained model
model = joblib.load('results/force_detection_model.pkl')

# 2. Prepare your new data
new_data = pd.read_csv('new_imu_measurements.csv')

# 3. Make predictions
force_predictions = model.predict(new_data)
# Output: [0.5, 1.2, 3.4, 2.1, ...]
#         Predicted force values

# 4. Interpret results
for i, force in enumerate(force_predictions):
    if force <= 2.18:
        comfort = "Comfortable"
    elif force <= 3.09:
        comfort = "Moderate"
    else:
        comfort = "Uncomfortable"
    print(f"Sample {i}: Force = {force:.2f} → {comfort}")
'''

print(example)
print()

print("=" * 80)
print("Step 4: Real-World Analogy")
print("=" * 80)
print()

print("""
Imagine you're a chef:

1. TRAINING THE MODEL:
   - You spend hours learning to cook a perfect dish
   - You try different recipes, adjust ingredients
   - You learn what works and what doesn't
   - This is like training the ML model

2. SAVING TO .PKL:
   - You write down the perfect recipe
   - You save it in a recipe book (.pkl file)
   - This is like saving the trained model

3. USING THE .PKL FILE:
   - Later, you open the recipe book
   - You follow the saved recipe
   - You cook the dish perfectly without relearning
   - This is like loading and using the .pkl model

The .pkl file = Your saved recipe (trained model)
Loading it = Opening the recipe book
Using it = Cooking with the recipe (making predictions)
""")
print()

print("=" * 80)
print("SUMMARY")
print("=" * 80)
print("""
✓ .pkl = Python Pickle file (saved Python objects)
✓ Your files contain trained machine learning models
✓ comfort_classifier.pkl → Predicts Comfortable (0) or Uncomfortable (1)
✓ force_detection_model.pkl → Predicts force values (numbers)
✓ Load with: joblib.load('path/to/file.pkl')
✓ Use with: model.predict(new_data)
✓ No retraining needed - just load and use!
""")
print()

