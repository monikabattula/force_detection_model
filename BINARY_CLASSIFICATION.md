# Binary Comfort Classification (Label 0 vs Label 1)

## Overview

The model can now predict **binary comfort labels**:
- **Label 0**: Comfortable (force below threshold)
- **Label 1**: Uncomfortable (force above threshold)

## How It Works

1. **Threshold Determination**: Automatically determines comfort threshold using multiple methods
2. **Label Creation**: Creates binary labels based on threshold (85% of combined threshold)
3. **Classification**: Trains a Random Forest classifier to predict 0 (comfort) or 1 (discomfort)

## Usage

### Run Binary Classifier

```bash
python main.py --model_type comfort_binary
```

### Results from Latest Run

**Class Distribution:**
- Comfortable (0): 1,269 samples (59.8%)
- Uncomfortable (1): 853 samples (40.2%)
- Comfort threshold: 3.6310

**Model Performance:**
- **Test Accuracy**: 82.35%
- **Test F1-Score**: 0.8181
- **Test ROC-AUC**: 0.9335 (excellent!)
- **Cross-Validation**: 0.8180 ± 0.0302

**Confusion Matrix (Test Set):**
```
                Predicted
              Comfort  Discomfort
Actual Comfort   237        17   (93% recall)
Actual Discomfort   58       113  (66% recall)
```

**Classification Report:**
- Comfortable (0): Precision 0.80, Recall 0.93, F1 0.86
- Uncomfortable (1): Precision 0.87, Recall 0.66, F1 0.75

## Interpretation

### Model Performance
- **High Accuracy (82%)**: Model correctly classifies most samples
- **High ROC-AUC (0.93)**: Excellent discrimination between classes
- **Good Precision**: When model predicts discomfort, it's usually correct (87%)
- **High Recall for Comfort**: Model rarely misses comfortable cases (93% recall)

### Class Imbalance Handling
- Model uses `class_weight='balanced'` to handle imbalanced classes
- This ensures both classes are treated equally during training

## Top Features for Classification

1. MAG_z_mean (2.30%)
2. MAG_z_rms (2.15%)
3. MAG_z_median (1.76%)
4. MAG_z_q75 (1.63%)
5. MAG_z_max (1.47%)

**Note**: Magnetometer (MAG) features are most important for comfort classification.

## Output Files

1. **comfort_classifier.pkl**: Trained binary classifier
2. **extracted_features.csv**: Features with comfort labels

## Using the Trained Classifier

### Python Code Example

```python
from src.comfort_classifier import ComfortClassifier
import pandas as pd

# Load trained classifier
classifier = ComfortClassifier()
classifier.load('results/comfort_classifier.pkl')

# Load features (without labels)
features = pd.read_csv('results/extracted_features.csv')

# Make predictions
predictions = classifier.predict(features)  # Returns 0 or 1

# Get probabilities
probabilities = classifier.predict_proba(features)
# Returns array: [P(comfortable), P(uncomfortable)]

# Example
for i in range(10):
    pred = predictions[i]
    prob = probabilities[i]
    comfort_level = "Comfortable" if pred == 0 else "Uncomfortable"
    print(f"Sample {i}: {comfort_level} (P={prob[0]:.2f}/{prob[1]:.2f})")
```

## Comparison: Regression vs Binary Classification

| Aspect | Regression Model | Binary Classifier |
|--------|-----------------|-------------------|
| **Output** | Continuous force value | 0 (comfort) or 1 (discomfort) |
| **Use Case** | Need exact force value | Need comfort/discomfort decision |
| **Accuracy** | R² = 0.59 (test) | Accuracy = 82% (test) |
| **Interpretation** | More precise | Easier to interpret |
| **Threshold** | Manual threshold needed | Built-in threshold |

## Advantages of Binary Classification

1. **Simpler Interpretation**: Direct comfort/discomfort decision
2. **Better Performance**: 82% accuracy vs 59% R² for regression
3. **Built-in Threshold**: No need to manually determine threshold
4. **Probability Scores**: Provides confidence in predictions
5. **Class Imbalance Handling**: Automatically handles unbalanced data

## When to Use Each Model

### Use Regression Model When:
- You need exact force values
- You want to understand force magnitude
- You need continuous predictions

### Use Binary Classifier When:
- You only need comfort/discomfort decision
- You want simpler interpretation
- You need probability scores
- You want better classification accuracy

## Model Selection

You can choose the model type:

```bash
# Regression (predicts force value)
python main.py --model_type regression

# Binary Classification (predicts 0 or 1)
python main.py --model_type comfort_binary
```

## Summary

✅ **Binary classification is implemented and working!**

- Label 0 = Comfortable
- Label 1 = Uncomfortable
- 82% test accuracy
- 93% ROC-AUC (excellent discrimination)
- Model saved to `results/comfort_classifier.pkl`

The classifier automatically determines the comfort threshold and creates binary labels, making it easy to predict comfort vs discomfort from IMU features.


