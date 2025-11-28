# Force Detection Model for Skin Contact

## 📋 Overview

This project implements a **machine learning-based force detection system** that analyzes IMU (Inertial Measurement Unit) sensor data to:
- **Predict** force magnitude applied on skin during contact
- **Classify** comfort levels (Comfortable, Moderate, Uncomfortable)
- **Determine** comfort thresholds using multiple methods

### Key Features

✅ **Multi-sensor data fusion** (Accelerometer, Gyroscope, Magnetometer)  
✅ **Comprehensive feature extraction** (200+ features per window)  
✅ **Dual model approach** (Regression + Binary Classification)  
✅ **Robust threshold determination** (5 complementary methods)  
✅ **Production-ready models** (saved as .pkl files)

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or navigate to project directory
cd force_detection_model

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Data

Ensure your data files are in the correct locations:
- **IMU data**: `~/Downloads/Actual Experimets 2/` (or specify with `--imu_path`)
- **Phone data**: `~/Downloads/Phone_10-24-2025/` (or specify with `--phone_path`)

**Data Format**:
- IMU files: `*_imu.csv` with columns: `timestamp_ms, type, x, y, z`
- Phone files: `*timeseries*.csv` with columns: `Time, Fn, Ft, MeanStress, ...`

### 3. Run the Model

```bash
# Basic usage (default settings)
python main.py

# Advanced usage (custom settings)
python main.py \
    --imu_path ~/Downloads/Actual\ Experimets\ 2 \
    --phone_path ~/Downloads/Phone_10-24-2025 \
    --output_dir ./results \
    --model_type comfort_binary \
    --window_size 100 \
    --sampling_rate 100.0
```

### 4. Check Results

Results are saved in `./results/`:
- `extracted_features.csv` - All extracted features
- `force_detection_model.pkl` - Trained regression model
- `comfort_classifier.pkl` - Trained binary classifier
- `comfort_thresholds.txt` - Threshold values and explanations

---

## 📁 Project Structure

```
force_detection_model/
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Data loading and organization
│   ├── preprocessing.py         # IMU data preprocessing pipeline
│   ├── feature_extraction.py    # Feature extraction (200+ features)
│   ├── model.py                 # Regression model for force prediction
│   ├── comfort_classifier.py   # Binary classifier (Comfortable/Uncomfortable)
│   └── comfort_threshold.py    # Comfort threshold determination
├── main.py                      # Main execution script
├── test_setup.py                # Setup verification script
├── requirements.txt              # Python dependencies
├── README.md                    # This file
├── COMPREHENSIVE_DOCUMENTATION.md  # Complete implementation guide
└── COMPLETE_PKL_GUIDE.md        # Guide to using .pkl files
```

---

## 🔄 Complete Workflow

```
1. DATA LOADING
   └──> Discovers and loads IMU + Phone CSV files
   
2. PREPROCESSING
   └──> Outlier removal → Filtering → Resampling → Synchronization
   
3. FEATURE EXTRACTION
   └──> Statistical + Frequency + Time domain + Correlation features
   
4. MODEL TRAINING
   └──> Random Forest (Regression or Classification)
   
5. THRESHOLD DETERMINATION
   └──> 5 methods combined → Comfort zones
   
6. OUTPUT
   └──> Models (.pkl) + Features (CSV) + Thresholds (TXT)
```

**For detailed flow, see [COMPREHENSIVE_DOCUMENTATION.md](COMPREHENSIVE_DOCUMENTATION.md)**

---

## 📊 Model Types

### 1. Regression Model (`--model_type regression`)

**Purpose**: Predicts continuous force values

**Output**: Force magnitude (e.g., 0.5, 1.2, 3.4)

**Metrics**:
- MSE (Mean Squared Error)
- MAE (Mean Absolute Error)
- R² (Coefficient of Determination)

**Example**:
```python
from src.model import ForceDetectionModel
model = ForceDetectionModel()
model.load('results/force_detection_model.pkl')
force_predictions = model.predict(new_data)
```

---

### 2. Binary Classifier (`--model_type comfort_binary`)

**Purpose**: Classifies as Comfortable (0) or Uncomfortable (1)

**Output**: Binary labels [0, 0, 1, 0, ...]

**Metrics**:
- Accuracy
- F1-Score
- ROC-AUC
- Confusion Matrix

**Example**:
```python
from src.comfort_classifier import ComfortClassifier
classifier = ComfortClassifier()
classifier.load('results/comfort_classifier.pkl')
predictions = classifier.predict(new_data)
probabilities = classifier.predict_proba(new_data)
```

---

## 🎯 Comfort Thresholds

The system determines comfort thresholds using **5 complementary methods**:

1. **Percentile-Based**: 85th percentile of force distribution
2. **Stress-Based**: 80th percentile of stress values
3. **Gradient-Based**: 90th percentile of force gradients
4. **Anomaly Detection**: Isolation Forest-based threshold
5. **Combined** (RECOMMENDED): Weighted average of all methods

**Comfort Zones**:
- **Comfortable**: Force ≤ 60% of threshold
- **Moderate**: 60% < Force ≤ 85% of threshold
- **Uncomfortable**: Force > 85% of threshold

---

## 📈 Feature Extraction

The system extracts **~386 features** per window:

### Statistical Features (126 features)
- Mean, Std, Variance, Min, Max, Range
- Median, Quartiles (Q25, Q75), IQR
- Skewness, Kurtosis, RMS, MAD

### Frequency Domain Features (90 features)
- Dominant frequency
- Spectral centroid, spread, energy, entropy
- Power in bands: low (0-5 Hz), mid (5-15 Hz), high (>15 Hz)

### Time Domain Features (72 features)
- Zero crossing rate
- Peak count, mean, std
- Autocorrelation
- Rate of change (derivatives)

### Correlation Features (18 features)
- Cross-axis correlations (xy, xz, yz)
- Variance ratios

### Force-Specific Features (10 features)
- Jerk (rate of change of acceleration)
- Impact score
- Gyroscope magnitude
- Acc-Gyr ratio

### Phone Data Features (if available)
- Force normal (Fn), Force tangential (Ft)
- Mean stress, Mean strain

---

## 🔧 Command-Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--imu_path` | `~/Downloads/Actual Experimets 2` | Path to IMU data directory |
| `--phone_path` | `~/Downloads/Phone_10-24-2025` | Path to Phone data directory |
| `--output_dir` | `./results` | Output directory for results |
| `--model_type` | `regression` | Model type: `regression`, `classification`, or `comfort_binary` |
| `--window_size` | `100` | Window size for feature extraction (samples) |
| `--sampling_rate` | `100.0` | Target sampling rate (Hz) |

---

## 📚 Documentation

- **[COMPREHENSIVE_DOCUMENTATION.md](COMPREHENSIVE_DOCUMENTATION.md)**: Complete implementation guide
  - System architecture
  - Complete data flow
  - Module-by-module explanation
  - Algorithm details
  - Troubleshooting

- **[COMPLETE_PKL_GUIDE.md](COMPLETE_PKL_GUIDE.md)**: Guide to using .pkl model files
  - What are .pkl files
  - How to load and use models
  - Code examples

---

## 🧪 Testing Setup

Verify your setup:

```bash
python test_setup.py
```

This checks:
- ✓ Required packages installed
- ✓ Project modules importable
- ✓ Data paths exist

---

## 📦 Dependencies

```
numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
scipy==1.11.1
matplotlib==3.7.2
seaborn==0.12.2
joblib==1.3.1
tqdm==4.65.0
```

---

## 🎓 Understanding the Implementation

### Why Preprocessing?

- **Noise Reduction**: IMU sensors are noisy → Lowpass filtering
- **Gravity Removal**: Accelerometer includes gravity → Highpass filtering
- **Outlier Removal**: Sensor glitches → Z-score method
- **Resampling**: Different sampling rates → Uniform 100 Hz
- **Synchronization**: Time alignment between IMU and Phone data

### Why Multiple Features?

Different force patterns appear in different domains:
- **Statistical**: Magnitude information
- **Frequency**: Pattern information
- **Time domain**: Dynamic information
- **Correlation**: Relationship information

### Why Random Forest?

- Handles non-linear relationships
- Robust to outliers
- Provides feature importance
- Works with many features
- Fast training and prediction

---

## 🐛 Troubleshooting

### No features extracted
- Check IMU data has valid timestamps
- Verify sensor readings are not all NaN
- Reduce `window_size` if data is short

### Model not training
- Ensure `force_normal` column exists in features
- Check force values are valid (not all NaN/zero)
- Verify data paths are correct

### Synchronization problems
- Check timestamp formats match
- Ensure overlapping time ranges
- Adjust `time_tolerance` parameter

**For more troubleshooting, see [COMPREHENSIVE_DOCUMENTATION.md](COMPREHENSIVE_DOCUMENTATION.md#troubleshooting)**

---

## 📊 Example Output

### Training Metrics (Regression)
```
Training Metrics:
  train_mse: 0.3475
  train_mae: 0.4303
  train_r2: 0.9241
  test_mse: 1.9767
  test_mae: 1.0175
  test_r2: 0.5879
```

### Training Metrics (Binary Classifier)
```
Training Metrics:
  Train Accuracy: 0.9976
  Test Accuracy: 0.8235
  Test F1-Score: 0.8181
  Test ROC-AUC: 0.9335
```

### Comfort Thresholds
```
Comfort Thresholds:
  percentile_threshold: 4.4922
  stress_threshold: 4.4922
  gradient_threshold: 0.1350
  anomaly_threshold: 4.5433
  combined_threshold: 3.6310  (RECOMMENDED)

Comfort Zones:
- Comfortable: Force <= 2.1786
- Moderate: 2.1786 < Force <= 3.0863
- Uncomfortable: Force > 3.0863
```

---

## 🔮 Future Improvements

- [ ] Deep learning models (LSTM, CNN)
- [ ] Real-time prediction pipeline
- [ ] User-specific threshold calibration
- [ ] Multi-sensor fusion enhancements
- [ ] Edge device deployment

---

## 📝 License

This project is for research and educational purposes.

---

## 👥 Author

For questions or issues, refer to:
- Code documentation in each module
- [COMPREHENSIVE_DOCUMENTATION.md](COMPREHENSIVE_DOCUMENTATION.md)
- Module docstrings

---

## 🎯 Summary

This project provides a **complete end-to-end solution** for:
1. ✅ Loading and preprocessing IMU sensor data
2. ✅ Extracting comprehensive features
3. ✅ Training machine learning models
4. ✅ Determining comfort thresholds
5. ✅ Making predictions on new data

**Everything is documented, modular, and ready to use!**
