# Quick Reference Guide - Force Detection Model

## 📚 Documentation Index

1. **[README.md](README.md)** - Project overview and quick start
2. **[COMPREHENSIVE_DOCUMENTATION.md](COMPREHENSIVE_DOCUMENTATION.md)** - Complete implementation guide
3. **[DATA_FLOW_DIAGRAM.md](DATA_FLOW_DIAGRAM.md)** - Visual flow diagrams
4. **[COMPLETE_PKL_GUIDE.md](COMPLETE_PKL_GUIDE.md)** - Guide to using .pkl files
5. **[QUICK_REFERENCE.md](QUICK_REFERENCE.md)** - This file (quick reference)

---

## 🚀 Quick Commands

### Run the Model
```bash
# Basic
python main.py

# With custom settings
python main.py --model_type comfort_binary --window_size 100
```

### Test Setup
```bash
python test_setup.py
```

### Use Trained Model
```python
from src.comfort_classifier import ComfortClassifier
classifier = ComfortClassifier()
classifier.load('results/comfort_classifier.pkl')
predictions = classifier.predict(new_data)
```

---

## 📊 Module Quick Reference

| Module | Purpose | Key Class | Main Method |
|--------|---------|-----------|-------------|
| `data_loader.py` | Load CSV files | `DataLoader` | `load_all_data()` |
| `preprocessing.py` | Clean/filter data | `IMUPreprocessor` | `preprocess_imu_data()` |
| `feature_extraction.py` | Extract features | `FeatureExtractor` | `extract_features()` |
| `model.py` | Regression model | `ForceDetectionModel` | `train()`, `predict()` |
| `comfort_classifier.py` | Binary classifier | `ComfortClassifier` | `train()`, `predict()` |
| `comfort_threshold.py` | Thresholds | `ComfortThresholdDeterminer` | `determine_thresholds()` |

---

## 🔄 Complete Flow (Summary)

```
1. Load Data (CSV files)
   ↓
2. Preprocess (clean, filter, resample, sync)
   ↓
3. Extract Features (386 features per window)
   ↓
4. Train Model (Random Forest)
   ↓
5. Determine Thresholds (5 methods)
   ↓
6. Save Results (.pkl, CSV, TXT)
```

---

## 📈 Feature Categories

| Category | Count | Examples |
|----------|-------|----------|
| Statistical | 126 | Mean, Std, Median, Q25, Q75, IQR, Skewness, Kurtosis |
| Frequency | 90 | Dominant freq, Spectral centroid, Power bands |
| Time Domain | 72 | Zero crossing, Peaks, Autocorrelation, Derivatives |
| Correlation | 18 | Cross-axis correlations, Variance ratios |
| Force-Specific | 10 | Jerk, Impact score, Gyro magnitude |
| **Total** | **386** | |

---

## 🎯 Model Types

### Regression Model
- **Purpose**: Predict force values
- **Output**: Continuous numbers (0.5, 1.2, 3.4, ...)
- **Metrics**: MSE, MAE, R²
- **File**: `force_detection_model.pkl`

### Binary Classifier
- **Purpose**: Classify comfort
- **Output**: 0 (Comfortable) or 1 (Uncomfortable)
- **Metrics**: Accuracy, F1-Score, ROC-AUC
- **File**: `comfort_classifier.pkl`

---

## 🔧 Preprocessing Steps

1. **Outlier Removal**: Z-score > 3.0 → replace with median
2. **Resampling**: To uniform 100 Hz
3. **Lowpass Filter**: 20 Hz cutoff (remove noise)
4. **Highpass Filter**: 0.5 Hz cutoff (remove gravity)
5. **Synchronization**: Time-align IMU and Phone data

---

## 📊 Threshold Methods

1. **Percentile-Based**: 85th percentile
2. **Stress-Based**: 80th percentile of stress
3. **Gradient-Based**: 90th percentile of gradients
4. **Anomaly Detection**: Isolation Forest
5. **Combined**: Weighted average (RECOMMENDED)

**Comfort Zones**:
- Comfortable: ≤ 60% of threshold
- Moderate: 60-85% of threshold
- Uncomfortable: > 85% of threshold

---

## 📁 Output Files

| File | Size | Contents |
|------|------|----------|
| `extracted_features.csv` | ~16 MB | All features (2,324 windows × 386 features) |
| `force_detection_model.pkl` | ~4 MB | Trained regression model |
| `comfort_classifier.pkl` | ~2 MB | Trained binary classifier |
| `comfort_thresholds.txt` | ~2 KB | Threshold values and explanations |

---

## 🐛 Common Issues

| Issue | Solution |
|-------|----------|
| No features extracted | Check IMU data has valid timestamps |
| Model not training | Ensure `force_normal` column exists |
| Synchronization problems | Check timestamp formats match |
| Poor performance | Collect more training data |

---

## 💡 Key Concepts

### Why Preprocessing?
- IMU sensors are noisy → filtering needed
- Gravity affects accelerometer → removal needed
- Different sampling rates → resampling needed
- Time misalignment → synchronization needed

### Why Multiple Features?
- Different patterns in different domains
- Statistical: magnitude
- Frequency: patterns
- Time domain: dynamics
- Correlation: relationships

### Why Random Forest?
- Handles non-linear relationships
- Robust to outliers
- Feature importance
- Works with many features

---

## 📝 Code Examples

### Load and Use Regression Model
```python
from src.model import ForceDetectionModel
import pandas as pd

model = ForceDetectionModel()
model.load('results/force_detection_model.pkl')

new_data = pd.read_csv('new_imu_data.csv')
force_predictions = model.predict(new_data)
```

### Load and Use Binary Classifier
```python
from src.comfort_classifier import ComfortClassifier
import pandas as pd

classifier = ComfortClassifier()
classifier.load('results/comfort_classifier.pkl')

new_data = pd.read_csv('new_imu_data.csv')
predictions = classifier.predict(new_data)
probabilities = classifier.predict_proba(new_data)
```

### Check Required Features
```python
import joblib

data = joblib.load('results/comfort_classifier.pkl')
print("Required features:", data['feature_names'])
print("Number of features:", len(data['feature_names']))
```

---

## 🎓 Understanding the Output

### Regression Model Output
```python
predictions = [0.5, 1.2, 3.4, 2.1, ...]  # Force values
```

### Binary Classifier Output
```python
predictions = [0, 0, 1, 0, 1, ...]  # 0=Comfortable, 1=Uncomfortable
probabilities = [[0.95, 0.05], [0.87, 0.13], ...]  # [prob_comfort, prob_discomfort]
```

### Comfort Zones
```python
if force <= 2.18:
    comfort = "Comfortable"
elif force <= 3.09:
    comfort = "Moderate"
else:
    comfort = "Uncomfortable"
```

---

## 🔗 Related Documentation

- **Full Implementation**: See [COMPREHENSIVE_DOCUMENTATION.md](COMPREHENSIVE_DOCUMENTATION.md)
- **Visual Flow**: See [DATA_FLOW_DIAGRAM.md](DATA_FLOW_DIAGRAM.md)
- **Using Models**: See [COMPLETE_PKL_GUIDE.md](COMPLETE_PKL_GUIDE.md)
- **Project Overview**: See [README.md](README.md)

---

## 📞 Need Help?

1. Check module docstrings (in-code documentation)
2. Read [COMPREHENSIVE_DOCUMENTATION.md](COMPREHENSIVE_DOCUMENTATION.md)
3. Review [DATA_FLOW_DIAGRAM.md](DATA_FLOW_DIAGRAM.md) for visual understanding
4. Check troubleshooting section in comprehensive docs

---

**This quick reference provides essential information at a glance. For detailed explanations, refer to the comprehensive documentation.**

