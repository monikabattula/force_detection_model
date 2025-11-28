# Complete Guide to .pkl Files

## What is a .pkl File?

**`.pkl`** stands for **"pickle"** - it's Python's way of saving objects to disk.

### Simple Analogy:
Think of training a model like learning to ride a bike:
- **Training** = Learning to ride (takes time, practice, effort)
- **.pkl file** = A video recording of you riding perfectly
- **Loading .pkl** = Playing the video (instant, no learning needed!)

## Your .pkl Files

You have **2 trained models** saved:

### 1. `comfort_classifier.pkl` (2.02 MB)
- **Type**: Binary Classifier
- **Purpose**: Predicts if force is Comfortable or Uncomfortable
- **Output**: 
  - `0` = Comfortable
  - `1` = Uncomfortable
- **Comfort Threshold**: 3.6310

### 2. `force_detection_model.pkl` (3.96 MB)
- **Type**: Regression Model
- **Purpose**: Predicts actual force values
- **Output**: Continuous numbers (e.g., 0.5, 1.2, 3.4, etc.)

## What's Inside a .pkl File?

When you save a model, it contains:
1. **The trained model** (all decision trees, learned parameters)
2. **Feature scaler** (used to normalize input data)
3. **Feature names** (which columns the model expects)
4. **Configuration** (model type, thresholds, etc.)

## How to Use Your .pkl Files

### Method 1: Using the Model Classes (Recommended)

```python
import joblib
import pandas as pd
from src.comfort_classifier import ComfortClassifier
from src.model import ForceDetectionModel

# ============================================
# Using Comfort Classifier
# ============================================
# Load the model
classifier = ComfortClassifier()
classifier.load('results/comfort_classifier.pkl')

# Load your new data
new_data = pd.read_csv('your_new_imu_data.csv')

# Make predictions
predictions = classifier.predict(new_data)
# Returns: [0, 0, 1, 0, 1, ...] where 0=Comfortable, 1=Uncomfortable

# Get probabilities
probabilities = classifier.predict_proba(new_data)
# Returns: [[0.95, 0.05], [0.87, 0.13], ...]
#          [prob_comfortable, prob_uncomfortable]

# Interpret results
for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
    comfort = "Comfortable" if pred == 0 else "Uncomfortable"
    confidence = prob[pred] * 100
    print(f"Sample {i}: {comfort} ({confidence:.1f}% confidence)")


# ============================================
# Using Force Detection Model
# ============================================
# Load the model
model = ForceDetectionModel()
model.load('results/force_detection_model.pkl')

# Make predictions
force_predictions = model.predict(new_data)
# Returns: [0.5, 1.2, 3.4, 2.1, ...] - predicted force values

# Interpret with comfort zones
for i, force in enumerate(force_predictions):
    if force <= 2.18:
        comfort = "Comfortable"
    elif force <= 3.09:
        comfort = "Moderate"
    else:
        comfort = "Uncomfortable"
    print(f"Sample {i}: Force = {force:.2f} → {comfort}")
```

### Method 2: Direct Dictionary Access

```python
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# ============================================
# Using Comfort Classifier (Direct Access)
# ============================================
# Load the saved dictionary
data = joblib.load('results/comfort_classifier.pkl')

# Extract components
model = data['model']
scaler = data['scaler']
feature_names = data['feature_names']
threshold = data.get('comfort_threshold', 3.6310)

# Prepare new data
new_data = pd.read_csv('your_new_imu_data.csv')
X = new_data[feature_names].fillna(0).values
X_scaled = scaler.transform(X)

# Make predictions
predictions = model.predict(X_scaled)
probabilities = model.predict_proba(X_scaled)

# ============================================
# Using Force Detection Model (Direct Access)
# ============================================
# Load the saved dictionary
data = joblib.load('results/force_detection_model.pkl')

# Extract components
model = data['model']
scaler = data['scaler']
feature_names = data['feature_names']

# Prepare new data
new_data = pd.read_csv('your_new_imu_data.csv')
X = new_data[feature_names].fillna(0).values
X_scaled = scaler.transform(X)

# Make predictions
force_predictions = model.predict(X_scaled)
```

## Important Requirements

⚠️ **Your new data MUST have:**
1. The same features (columns) as training data
2. The same feature names
3. Same data types

You can check what features are needed:
```python
# Check required features
data = joblib.load('results/comfort_classifier.pkl')
print("Required features:", data['feature_names'])
print("Number of features:", len(data['feature_names']))
```

## Why Use .pkl Files?

### Benefits:
1. **Speed**: No retraining needed (saves hours/days)
2. **Portability**: Share models with others
3. **Reproducibility**: Same model, same predictions
4. **Efficiency**: Use trained models in production

### Without .pkl:
- ❌ Retrain model every time (slow, expensive)
- ❌ Need original training data
- ❌ Takes hours/days to train

### With .pkl:
- ✅ Load in seconds
- ✅ No training data needed
- ✅ Ready to use immediately

## File Structure

```
results/
├── comfort_classifier.pkl      # Binary classifier (2.02 MB)
├── force_detection_model.pkl    # Regression model (3.96 MB)
├── extracted_features.csv       # All extracted features
└── comfort_thresholds.txt      # Threshold documentation
```

## Summary

| Aspect | Explanation |
|--------|-------------|
| **What** | Python Pickle file - saved Python objects |
| **Contains** | Trained model + scaler + feature names + config |
| **Purpose** | Save trained models for later use |
| **Usage** | Load with `joblib.load()` or model's `load()` method |
| **Benefit** | No retraining needed - instant predictions |

## Quick Reference

```python
# Load model
from src.comfort_classifier import ComfortClassifier
classifier = ComfortClassifier()
classifier.load('results/comfort_classifier.pkl')

# Predict
predictions = classifier.predict(new_data)

# Get probabilities
probabilities = classifier.predict_proba(new_data)
```

That's it! Your .pkl files are your trained models ready to use! 🚀

