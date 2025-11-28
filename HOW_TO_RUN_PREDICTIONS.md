# How to Run Predictions

## 🚀 Quick Start - Running Predictions

### Step 1: Ensure Models Are Trained

First, make sure you have trained models:

```bash
# Train the models (if not already done)
python3 main.py --model_type comfort_binary
```

This creates:
- `results/comfort_classifier.pkl` - Binary classifier
- `results/force_detection_model.pkl` - Regression model
- `results/extracted_features.csv` - Feature data

### Step 2: Run Predictions

```bash
# Run predictions on all data
python3 run_predictions.py
```

This will:
- Load trained models
- Make predictions on all feature windows
- Show statistics and sample predictions
- Compare with actual values (if available)

---

## 📊 What You'll See

### Regression Model Predictions

```
REGRESSION MODEL - FORCE PREDICTIONS
  ✓ Model loaded successfully
  ✓ Predictions completed
  ✓ Predicted 2324 force values

PREDICTION STATISTICS:
  Mean predicted force: 1.917432
  Median predicted force: 1.395982
  Min predicted force: 0.004914
  Max predicted force: 12.211021

COMFORT LEVEL DISTRIBUTION:
  Comfortable: 1383 samples (59.51%)
  Moderate: 176 samples (7.57%)
  Uncomfortable: 765 samples (32.92%)
```

### Binary Classifier Predictions

```
BINARY CLASSIFIER - COMFORT PREDICTIONS
  ✓ Model loaded successfully
  ✓ Predictions completed
  ✓ Predicted 2324 comfort levels

PREDICTION STATISTICS:
  Comfortable (0): 1505 samples (64.76%)
  Uncomfortable (1): 819 samples (35.24%)
  Mean confidence: 61.13%
```

---

## 💻 Using Models in Your Code

### Method 1: Regression Model (Force Values)

```python
from src.model import ForceDetectionModel
import pandas as pd

# Load the trained model
model = ForceDetectionModel()
model.load('results/force_detection_model.pkl')

# Load your new data (must have same features as training)
new_data = pd.read_csv('your_new_imu_data.csv')

# Make predictions
force_predictions = model.predict(new_data)
print(force_predictions)
# Output: [0.5, 1.2, 3.4, 2.1, ...] - force values

# Interpret with comfort zones
for force in force_predictions:
    if force <= 2.18:
        print("Comfortable")
    elif force <= 3.09:
        print("Moderate")
    else:
        print("Uncomfortable")
```

### Method 2: Binary Classifier (Comfortable/Uncomfortable)

```python
from src.comfort_classifier import ComfortClassifier
import pandas as pd

# Load the trained model
classifier = ComfortClassifier()
classifier.load('results/comfort_classifier.pkl')

# Load your new data
new_data = pd.read_csv('your_new_imu_data.csv')

# Make predictions
predictions = classifier.predict(new_data)
print(predictions)
# Output: [0, 0, 1, 0, ...] where 0=Comfortable, 1=Uncomfortable

# Get probabilities
probabilities = classifier.predict_proba(new_data)
print(probabilities)
# Output: [[0.95, 0.05], [0.87, 0.13], ...]
#         [prob_comfortable, prob_uncomfortable]

# Interpret results
for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
    comfort_level = "Comfortable" if pred == 0 else "Uncomfortable"
    confidence = prob[pred] * 100
    print(f"Sample {i}: {comfort_level} ({confidence:.1f}% confidence)")
```

---

## 📋 Complete Example

```python
import pandas as pd
from src.comfort_classifier import ComfortClassifier

# 1. Load model
classifier = ComfortClassifier()
classifier.load('results/comfort_classifier.pkl')

# 2. Load new data (must have same features)
# Your data should have the same feature columns as training data
new_data = pd.read_csv('new_imu_measurements.csv')

# 3. Make predictions
predictions = classifier.predict(new_data)
probabilities = classifier.predict_proba(new_data)

# 4. Display results
print("Predictions:")
for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
    comfort = "Comfortable" if pred == 0 else "Uncomfortable"
    confidence = max(prob) * 100
    print(f"  Sample {i+1}: {comfort} ({confidence:.1f}% confidence)")
```

---

## 🎯 Prediction Results Summary

### Regression Model Results
- **Total Predictions**: 2,324 samples
- **Mean Force**: 1.92
- **Comfortable**: 59.51% of samples
- **Moderate**: 7.57% of samples
- **Uncomfortable**: 32.92% of samples

### Binary Classifier Results
- **Total Predictions**: 2,324 samples
- **Comfortable**: 64.76% of samples
- **Uncomfortable**: 35.24% of samples
- **Mean Confidence**: 61.13%

---

## 📁 Required Files

To run predictions, you need:

1. **Trained Models**:
   - `results/comfort_classifier.pkl` (for binary predictions)
   - `results/force_detection_model.pkl` (for force predictions)

2. **Feature Data**:
   - `results/extracted_features.csv` (for running on existing data)

3. **New Data** (for new predictions):
   - CSV file with same features as training data

---

## ⚠️ Important Notes

### Data Requirements

Your new data **MUST** have:
- Same feature columns as training data
- Same feature names
- Same data types

### Check Required Features

```python
import joblib

# Check what features the model expects
data = joblib.load('results/comfort_classifier.pkl')
print("Required features:", data['feature_names'])
print("Number of features:", len(data['feature_names']))
```

### Feature Extraction

If you have raw IMU data (not features), you need to:
1. Preprocess the data
2. Extract features using `FeatureExtractor`
3. Then make predictions

See `main.py` for the complete pipeline.

---

## 🔄 Complete Workflow

```
1. Train Models
   └──> python3 main.py --model_type comfort_binary

2. Run Predictions
   └──> python3 run_predictions.py

3. Use in Your Code
   └──> Load .pkl file and call predict()
```

---

## 📊 Output Files

After running predictions:

- `predictions_output.txt` - Complete prediction results
- Console output - Real-time prediction display

---

## 🎓 Understanding Predictions

### Regression Model Output
- **Values**: Continuous force values (0.5, 1.2, 3.4, ...)
- **Interpretation**: Higher values = more force
- **Comfort Zones**: Based on threshold (2.18, 3.09)

### Binary Classifier Output
- **Values**: 0 (Comfortable) or 1 (Uncomfortable)
- **Probabilities**: Confidence scores [0-1]
- **Interpretation**: 
  - 0 with high prob(0) = Very Comfortable
  - 1 with high prob(1) = Very Uncomfortable

---

## 🚀 Quick Commands

```bash
# Run predictions on all data
python3 run_predictions.py

# Train models first (if needed)
python3 main.py --model_type comfort_binary

# View detailed metrics
python3 detailed_metrics_and_predictions.py
```

---

**That's it! You're ready to run predictions!** 🎉

