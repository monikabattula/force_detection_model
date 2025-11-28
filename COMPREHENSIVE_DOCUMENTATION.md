# Force Detection Model - Comprehensive Documentation

## Table of Contents
1. [Project Overview](#project-overview)
2. [System Architecture](#system-architecture)
3. [Complete Data Flow](#complete-data-flow)
4. [Module-by-Module Implementation](#module-by-module-implementation)
5. [Algorithm Details](#algorithm-details)
6. [Usage Guide](#usage-guide)
7. [Output Files Explanation](#output-files-explanation)
8. [Troubleshooting](#troubleshooting)

---

## Project Overview

### What This Project Does

This project implements a **machine learning-based force detection system** that:
- Analyzes IMU (Inertial Measurement Unit) sensor data from a phone/device
- Predicts the force applied on skin during contact
- Determines comfort levels (Comfortable, Moderate, Uncomfortable)
- Provides binary classification (Comfortable vs Uncomfortable)

### Problem Statement

When a phone or device touches the skin, we need to:
1. **Detect** the force magnitude from sensor readings
2. **Classify** whether the force is comfortable or uncomfortable
3. **Determine** thresholds for comfort zones

### Solution Approach

We use **supervised machine learning** with:
- **Input**: IMU sensor data (Accelerometer, Gyroscope, Magnetometer)
- **Output**: Force predictions and comfort classifications
- **Method**: Random Forest models (both regression and classification)

---

## System Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    DATA SOURCES                                  │
├─────────────────────────────────────────────────────────────────┤
│  IMU Data (CSV)          │  Phone Sensor Data (CSV)            │
│  - Accelerometer         │  - Force measurements (Fn, Ft)      │
│  - Gyroscope            │  - Stress/Strain values              │
│  - Magnetometer         │  - Timestamps                        │
└────────────┬────────────┴──────────────┬───────────────────────┘
             │                            │
             ▼                            ▼
┌────────────────────┐      ┌──────────────────────┐
│   DATA LOADER      │      │   DATA LOADER        │
│  (data_loader.py)  │      │  (data_loader.py)    │
└─────────┬──────────┘      └──────────┬───────────┘
          │                            │
          └────────────┬───────────────┘
                       ▼
          ┌────────────────────────┐
          │   PREPROCESSING        │
          │  (preprocessing.py)   │
          │  - Outlier removal     │
          │  - Filtering          │
          │  - Resampling         │
          │  - Synchronization    │
          └───────────┬───────────┘
                      ▼
          ┌────────────────────────┐
          │  FEATURE EXTRACTION   │
          │ (feature_extraction.py)│
          │  - Statistical        │
          │  - Frequency domain   │
          │  - Time domain        │
          │  - Correlation        │
          └───────────┬───────────┘
                      ▼
          ┌────────────────────────┐
          │   MODEL TRAINING       │
          │     (model.py)        │
          │  - Random Forest      │
          │  - Regression/Classif │
          └───────────┬───────────┘
                      ▼
          ┌────────────────────────┐
          │ COMFORT THRESHOLD     │
          │ (comfort_threshold.py) │
          │  - Multi-method        │
          │  - Threshold calc     │
          └───────────┬───────────┘
                      ▼
          ┌────────────────────────┐
          │   OUTPUT FILES        │
          │  - .pkl models        │
          │  - Features CSV       │
          │  - Thresholds txt     │
          └────────────────────────┘
```

### Component Interaction

```
main.py (Orchestrator)
    │
    ├──> DataLoader.load_all_data()
    │       ├──> Discovers IMU files
    │       ├──> Discovers Phone files
    │       └──> Returns: (imu_list, phone_timeseries_list, phone_poi_list)
    │
    ├──> IMUPreprocessor.preprocess_imu_data()
    │       ├──> remove_outliers()
    │       ├──> resample_data()
    │       ├──> apply_lowpass_filter()
    │       ├──> apply_highpass_filter()
    │       └──> remove_gravity()
    │
    ├──> IMUPreprocessor.synchronize_with_phone_data()
    │       └──> Aligns timestamps between IMU and Phone data
    │
    ├──> FeatureExtractor.extract_features()
    │       ├──> extract_statistical_features()
    │       ├──> extract_frequency_features()
    │       ├──> extract_time_domain_features()
    │       ├──> extract_correlation_features()
    │       └──> Returns: DataFrame with 200+ features
    │
    ├──> ForceDetectionModel.train() OR ComfortClassifier.train()
    │       ├──> Train/test split
    │       ├──> Feature scaling
    │       ├──> Model training
    │       ├──> Cross-validation
    │       └──> Returns: Metrics dictionary
    │
    └──> ComfortThresholdDeterminer.determine_thresholds()
            ├──> percentile_based_threshold()
            ├──> stress_strain_based_threshold()
            ├──> gradient_based_threshold()
            ├──> anomaly_detection_threshold()
            └──> Returns: Combined threshold
```

---

## Complete Data Flow

### Step-by-Step Flow

#### **STEP 1: Data Loading** (`data_loader.py`)

**Purpose**: Discover and load all data files

**Process**:
1. **File Discovery**:
   - Scans IMU directory for `*_imu.csv` files
   - Scans Phone directory for `*timeseries*.csv` and `*poiData*.csv` files

2. **IMU Data Loading**:
   ```python
   # For each IMU file:
   - Reads CSV with columns: timestamp_ms, type, x, y, z
   - Separates by sensor type: ACC, GYR, MAG
   - Converts timestamp_ms → timestamp_s (seconds)
   - Returns: Dictionary {'ACC': DataFrame, 'GYR': DataFrame, 'MAG': DataFrame}
   ```

3. **Phone Data Loading**:
   ```python
   # Timeseries data:
   - Reads CSV with columns: Time, Fn, Ft, MeanStress, MeanStrain, ...
   - Cleans NaN values
   - Converts to numeric types
   
   # POI data:
   - Reads point-of-interest data
   - Similar cleaning process
   ```

**Output**: 
- `imu_data_list`: List of IMU data dictionaries
- `phone_timeseries_list`: List of phone timeseries DataFrames
- `phone_poi_list`: List of POI DataFrames

---

#### **STEP 2: Preprocessing** (`preprocessing.py`)

**Purpose**: Clean, filter, and prepare IMU data for feature extraction

**Why Preprocessing is Critical**:
- IMU sensors are noisy → Need filtering
- Gravity affects accelerometer → Need removal
- Different sampling rates → Need resampling
- Time misalignment → Need synchronization

**Process**:

1. **Outlier Removal** (Z-score method):
   ```python
   z_scores = |data - median| / std
   outliers = z_scores > 3.0
   Replace outliers with median value
   ```

2. **Resampling** (to 100 Hz):
   ```python
   # Original data may have irregular timestamps
   # Create uniform time grid at 100 Hz
   new_times = np.arange(min_time, max_time, 0.01)  # 0.01s = 100 Hz
   # Interpolate all sensor values to new time grid
   ```

3. **Lowpass Filtering** (20 Hz cutoff):
   ```python
   # Removes high-frequency noise
   # Uses Butterworth filter (4th order)
   # Keeps only frequencies < 20 Hz
   ```

4. **Highpass Filtering** (0.5 Hz cutoff):
   ```python
   # Removes gravity/DC component
   # Uses Butterworth filter (4th order)
   # Keeps only frequencies > 0.5 Hz
   # Applied only to accelerometer
   ```

5. **Gravity Removal**:
   ```python
   # For accelerometer only
   # Highpass filter removes DC component (gravity)
   # Leaves only dynamic acceleration
   ```

6. **Synchronization**:
   ```python
   # Aligns IMU and Phone data timestamps
   # Finds common time range
   # Normalizes both to start from 0
   # Filters to overlapping time window
   ```

**Output**: 
- Cleaned, filtered, synchronized IMU data
- Time-aligned Phone data

---

#### **STEP 3: Feature Extraction** (`feature_extraction.py`)

**Purpose**: Extract meaningful features from IMU data that correlate with force

**Why Multiple Feature Types**:
- Different force patterns show up in different domains
- Statistical features capture magnitude
- Frequency features capture patterns
- Time domain features capture dynamics

**Process**:

Uses **sliding window** approach:
- Window size: 100 samples (1 second at 100 Hz)
- Overlap: 50% (step size = 50 samples)
- For each window, extract features

**Feature Categories**:

1. **Statistical Features** (per axis: x, y, z):
   ```python
   - Mean, Std, Variance
   - Min, Max, Range
   - Median, Q25, Q75, IQR
   - Skewness, Kurtosis
   - RMS (Root Mean Square)
   - MAD (Median Absolute Deviation)
   # Total: 14 features × 3 axes × 3 sensors = 126 features
   ```

2. **Frequency Domain Features** (per axis):
   ```python
   # FFT analysis
   - Dominant frequency
   - Spectral centroid
   - Spectral spread
   - Spectral energy
   - Spectral entropy
   - Power in bands: low (0-5 Hz), mid (5-15 Hz), high (>15 Hz)
   # Total: ~10 features × 3 axes × 3 sensors = 90 features
   ```

3. **Time Domain Features** (per axis):
   ```python
   - Zero crossing rate
   - Peak count, mean, std
   - Autocorrelation (lag 1)
   - Rate of change (mean, std, max of derivatives)
   # Total: ~8 features × 3 axes × 3 sensors = 72 features
   ```

4. **Correlation Features**:
   ```python
   - Cross-axis correlations: xy, xz, yz
   - Variance ratios between axes
   # Total: ~6 features × 3 sensors = 18 features
   ```

5. **Force-Specific Features**:
   ```python
   - Jerk (rate of change of acceleration)
   - Impact score (detects sudden changes)
   - Gyroscope magnitude
   - Acc-Gyr ratio
   # Total: ~10 features
   ```

6. **Phone Data Features** (if available):
   ```python
   - Force normal (Fn)
   - Force tangential (Ft)
   - Mean stress
   - Mean strain
   # These become labels for training
   ```

**Total Features**: ~386 features per window

**Output**: 
- DataFrame with features for each window
- Columns: `window_start`, `window_end`, `feature1`, `feature2`, ..., `force_normal` (label)

---

#### **STEP 4: Model Training** (`model.py` or `comfort_classifier.py`)

**Purpose**: Train machine learning models to predict force from features

**Two Model Types**:

##### **A. Regression Model** (`ForceDetectionModel`)

**Purpose**: Predict continuous force values

**Process**:
1. **Data Preparation**:
   ```python
   # Split features and labels
   X = features_df[feature_columns]
   y = features_df['force_normal']
   
   # Remove invalid labels
   valid_mask = (y.notna()) & (y > 0)
   X = X[valid_mask]
   y = y[valid_mask]
   ```

2. **Train/Test Split**:
   ```python
   X_train, X_test, y_train, y_test = train_test_split(
       X, y, test_size=0.2, random_state=42
   )
   ```

3. **Feature Scaling**:
   ```python
   scaler = StandardScaler()
   X_train_scaled = scaler.fit_transform(X_train)
   X_test_scaled = scaler.transform(X_test)
   ```

4. **Model Training**:
   ```python
   model = RandomForestRegressor(
       n_estimators=100,
       max_depth=20,
       min_samples_split=5,
       min_samples_leaf=2,
       random_state=42
   )
   model.fit(X_train_scaled, y_train)
   ```

5. **Evaluation**:
   ```python
   # Metrics calculated:
   - MSE (Mean Squared Error)
   - MAE (Mean Absolute Error)
   - R² (Coefficient of Determination)
   - Cross-validation score
   ```

##### **B. Binary Classifier** (`ComfortClassifier`)

**Purpose**: Classify as Comfortable (0) or Uncomfortable (1)

**Process**:
1. **Label Creation**:
   ```python
   # Determine comfort threshold
   threshold = ComfortThresholdDeterminer.determine_thresholds()
   comfort_zone = threshold * 0.85
   
   # Create binary labels
   labels = (force > comfort_zone).astype(int)
   # 0 = Comfortable, 1 = Uncomfortable
   ```

2. **Training** (similar to regression):
   ```python
   model = RandomForestClassifier(
       n_estimators=100,
       class_weight='balanced',  # Handle class imbalance
       ...
   )
   ```

3. **Evaluation**:
   ```python
   # Metrics calculated:
   - Accuracy
   - F1-Score
   - ROC-AUC
   - Confusion Matrix
   - Classification Report
   ```

**Output**: 
- Trained model saved as `.pkl` file
- Training metrics
- Feature importance rankings

---

#### **STEP 5: Comfort Threshold Determination** (`comfort_threshold.py`)

**Purpose**: Determine force thresholds for comfort zones

**Why Multiple Methods**:
- No single method is perfect
- Combining methods increases robustness
- Different methods capture different aspects

**Methods**:

1. **Percentile-Based**:
   ```python
   # Remove outliers using IQR
   q1, q3 = np.percentile(force_data, [25, 75])
   iqr = q3 - q1
   filtered = force_data[(force >= q1-1.5*iqr) & (force <= q3+1.5*iqr)]
   
   # Use 85th percentile
   threshold = np.percentile(filtered, 85)
   ```

2. **Stress-Based**:
   ```python
   # Use MeanStress from phone data
   # 80th percentile of stress distribution
   threshold = np.percentile(stress_data, 80)
   ```

3. **Gradient-Based**:
   ```python
   # Calculate force gradients (rate of change)
   gradients = np.diff(force_data)
   # 90th percentile of gradient magnitude
   threshold = np.percentile(np.abs(gradients), 90)
   ```

4. **Anomaly Detection**:
   ```python
   # Use Isolation Forest
   iso_forest = IsolationForest(contamination=0.1)
   anomalies = iso_forest.fit_predict(force_data)
   
   # Threshold = 90th percentile of normal forces
   normal_forces = force_data[anomalies == 1]
   threshold = np.percentile(normal_forces, 90)
   ```

5. **Combined Threshold** (RECOMMENDED):
   ```python
   # Weighted average
   combined = (
       0.30 * percentile_threshold +
       0.30 * stress_threshold +
       0.20 * gradient_threshold +
       0.20 * anomaly_threshold
   )
   ```

**Comfort Zones**:
```python
comfortable_zone = threshold * 0.60
moderate_zone = threshold * 0.85

if force <= comfortable_zone:
    return "Comfortable"
elif force <= moderate_zone:
    return "Moderate"
else:
    return "Uncomfortable"
```

**Output**: 
- Threshold values for each method
- Combined threshold (recommended)
- Comfort zone boundaries

---

## Module-by-Module Implementation

### 1. `data_loader.py` - Data Loading Module

**Class**: `DataLoader`

**Key Methods**:
- `discover_files()`: Finds all CSV files in directories
- `load_imu_file()`: Loads and separates IMU data by sensor type
- `load_phone_timeseries()`: Loads phone sensor data
- `load_phone_poi()`: Loads point-of-interest data
- `load_all_data()`: Main method that loads everything

**Data Format Expected**:
- IMU: `timestamp_ms, type, x, y, z`
- Phone: `Time, Fn, Ft, MeanStress, MeanStrain, ...`

---

### 2. `preprocessing.py` - Preprocessing Module

**Class**: `IMUPreprocessor`

**Key Methods**:
- `remove_outliers()`: Z-score based outlier removal
- `resample_data()`: Resamples to uniform sampling rate
- `apply_lowpass_filter()`: Removes high-frequency noise
- `apply_highpass_filter()`: Removes DC/gravity component
- `remove_gravity()`: Removes gravity from accelerometer
- `preprocess_imu_data()`: Complete preprocessing pipeline
- `synchronize_with_phone_data()`: Time-aligns IMU and Phone data

**Parameters**:
- `sampling_rate`: Target rate (default: 100 Hz)
- `lowpass_cutoff`: Lowpass filter cutoff (default: 20 Hz)
- `highpass_cutoff`: Highpass filter cutoff (default: 0.5 Hz)

---

### 3. `feature_extraction.py` - Feature Extraction Module

**Class**: `FeatureExtractor`

**Key Methods**:
- `extract_statistical_features()`: Mean, std, percentiles, etc.
- `extract_frequency_features()`: FFT-based features
- `extract_time_domain_features()`: Peaks, zero crossings, etc.
- `extract_correlation_features()`: Cross-axis correlations
- `extract_features()`: Main method that extracts all features

**Parameters**:
- `window_size`: Size of sliding window (default: 100 samples)
- `overlap`: Overlap ratio (default: 0.5 = 50%)

---

### 4. `model.py` - Regression Model Module

**Class**: `ForceDetectionModel`

**Key Methods**:
- `train()`: Trains Random Forest regressor
- `predict()`: Makes force predictions
- `get_feature_importance()`: Returns feature importance
- `save()`: Saves model to .pkl file
- `load()`: Loads model from .pkl file

**Model Type**: `RandomForestRegressor`

---

### 5. `comfort_classifier.py` - Binary Classification Module

**Class**: `ComfortClassifier`

**Key Methods**:
- `create_labels_from_threshold()`: Creates binary labels (0/1)
- `train()`: Trains Random Forest classifier
- `predict()`: Predicts comfort (0) or discomfort (1)
- `predict_proba()`: Returns probability scores
- `save()`: Saves model to .pkl file
- `load()`: Loads model from .pkl file

**Model Type**: `RandomForestClassifier`

---

### 6. `comfort_threshold.py` - Threshold Determination Module

**Class**: `ComfortThresholdDeterminer`

**Key Methods**:
- `percentile_based_threshold()`: Statistical percentile method
- `stress_strain_based_threshold()`: Biomechanics-based method
- `gradient_based_threshold()`: Rate-of-change method
- `anomaly_detection_threshold()`: Isolation Forest method
- `determine_thresholds()`: Combines all methods
- `classify_comfort_level()`: Classifies force into comfort zones
- `get_threshold_explanation()`: Returns explanation text

---

### 7. `main.py` - Main Execution Script

**Purpose**: Orchestrates the entire pipeline

**Flow**:
1. Parse command-line arguments
2. Load data using `DataLoader`
3. Preprocess IMU data using `IMUPreprocessor`
4. Extract features using `FeatureExtractor`
5. Train model (regression or classification)
6. Determine comfort thresholds
7. Save results

**Command-Line Arguments**:
- `--imu_path`: Path to IMU data directory
- `--phone_path`: Path to Phone data directory
- `--output_dir`: Output directory
- `--model_type`: 'regression', 'classification', or 'comfort_binary'
- `--window_size`: Window size for feature extraction
- `--sampling_rate`: Target sampling rate

---

## Algorithm Details

### Random Forest Algorithm

**Why Random Forest?**
- Handles non-linear relationships
- Robust to outliers
- Provides feature importance
- Works well with many features
- No need for feature scaling (but we do it anyway for consistency)

**How It Works**:
1. Creates multiple decision trees (100 by default)
2. Each tree sees random subset of data (bootstrap sampling)
3. Each split uses random subset of features
4. Final prediction = average (regression) or majority vote (classification)

**Hyperparameters**:
- `n_estimators=100`: Number of trees
- `max_depth=20`: Maximum tree depth
- `min_samples_split=5`: Minimum samples to split node
- `min_samples_leaf=2`: Minimum samples in leaf node

---

## Usage Guide

### Basic Usage

```bash
# Run with default settings
python main.py

# This will:
# 1. Load data from default paths
# 2. Preprocess and extract features
# 3. Train regression model
# 4. Determine comfort thresholds
# 5. Save results to ./results/
```

### Advanced Usage

```bash
# Custom paths and model type
python main.py \
    --imu_path ~/Downloads/Actual\ Experimets\ 2 \
    --phone_path ~/Downloads/Phone_10-24-2025 \
    --output_dir ./results \
    --model_type comfort_binary \
    --window_size 100 \
    --sampling_rate 100.0
```

### Using Trained Models

```python
# Load and use comfort classifier
from src.comfort_classifier import ComfortClassifier
import pandas as pd

classifier = ComfortClassifier()
classifier.load('results/comfort_classifier.pkl')

new_data = pd.read_csv('new_imu_data.csv')
predictions = classifier.predict(new_data)
# Returns: [0, 0, 1, 0, ...] where 0=Comfortable, 1=Uncomfortable
```

---

## Output Files Explanation

### 1. `extracted_features.csv`

**Contents**: All extracted features for each window

**Columns**:
- `window_start`, `window_end`: Time boundaries
- `ACC_x_mean`, `ACC_x_std`, ...: Accelerometer features
- `GYR_x_mean`, `GYR_x_std`, ...: Gyroscope features
- `MAG_x_mean`, `MAG_x_std`, ...: Magnetometer features
- `force_normal`: Force label (if available)
- `dataset_id`: Which dataset this window came from

**Size**: ~16 MB (for 2,324 windows × 386 features)

---

### 2. `force_detection_model.pkl`

**Contents**: Trained regression model

**What's Inside**:
- Trained Random Forest regressor
- Feature scaler (StandardScaler)
- Feature names
- Model configuration

**Usage**:
```python
from src.model import ForceDetectionModel
model = ForceDetectionModel()
model.load('results/force_detection_model.pkl')
predictions = model.predict(new_data)
```

**Size**: ~4 MB

---

### 3. `comfort_classifier.pkl`

**Contents**: Trained binary classifier

**What's Inside**:
- Trained Random Forest classifier
- Feature scaler
- Feature names
- Comfort threshold value

**Usage**:
```python
from src.comfort_classifier import ComfortClassifier
classifier = ComfortClassifier()
classifier.load('results/comfort_classifier.pkl')
predictions = classifier.predict(new_data)
```

**Size**: ~2 MB

---

### 4. `comfort_thresholds.txt`

**Contents**: Threshold values and explanations

**Format**:
```
COMFORT THRESHOLDS
================================================================================

percentile_threshold: 4.4922
stress_threshold: 4.4922
gradient_threshold: 0.1350
anomaly_threshold: 4.5433
combined_threshold: 3.6310  (RECOMMENDED)

COMFORT ZONES:
- Comfortable: Force <= 2.1786
- Moderate: 2.1786 < Force <= 3.0863
- Uncomfortable: Force > 3.0863

[Detailed explanation of each method...]
```

---

## Troubleshooting

### Issue: No features extracted

**Possible Causes**:
- IMU data has no valid timestamps
- All sensor readings are NaN
- Window size too large for data length

**Solution**:
- Check IMU CSV files have `timestamp_ms` column
- Verify sensor data has valid x, y, z values
- Reduce `window_size` parameter

---

### Issue: Model not training

**Possible Causes**:
- No `force_normal` column in features
- All force values are NaN or zero
- No valid labels after filtering

**Solution**:
- Ensure phone data is properly synchronized
- Check that `force_normal` column exists and has valid values
- Verify data paths are correct

---

### Issue: Synchronization problems

**Possible Causes**:
- IMU and Phone data have no overlapping time range
- Timestamps are in different formats
- Data starts at different times

**Solution**:
- Check timestamp formats match
- Ensure both datasets have overlapping time periods
- Adjust `time_tolerance` parameter in `synchronize_with_phone_data()`

---

### Issue: Poor model performance

**Possible Causes**:
- Insufficient training data
- Features not discriminative
- Data quality issues
- Class imbalance (for classification)

**Solutions**:
- Collect more training data
- Try different feature combinations
- Check data preprocessing steps
- Use `class_weight='balanced'` for classification

---

## Key Design Decisions

### Why Sliding Windows?

- Captures temporal patterns
- Allows multiple samples from same dataset
- Handles variable-length recordings
- Enables real-time processing

### Why Multiple Feature Types?

- Different force patterns appear in different domains
- Statistical: magnitude information
- Frequency: pattern information
- Time domain: dynamic information
- Correlation: relationship information

### Why Multiple Threshold Methods?

- No single method is perfect
- Different methods capture different aspects
- Combining methods increases robustness
- Provides confidence in threshold value

### Why Random Forest?

- Handles non-linear relationships
- Robust to outliers
- Provides feature importance
- Works with many features
- Fast training and prediction

---

## Future Improvements

1. **Deep Learning Models**:
   - LSTM for temporal sequences
   - CNN for pattern recognition
   - Attention mechanisms

2. **Real-Time Processing**:
   - Streaming feature extraction
   - Online learning
   - Edge device deployment

3. **Personalization**:
   - User-specific thresholds
   - Adaptive models
   - Calibration procedures

4. **Advanced Features**:
   - Multi-sensor fusion
   - Context-aware features
   - Domain adaptation

---

## Conclusion

This documentation provides a complete understanding of:
- **What** the system does (force detection and comfort classification)
- **How** it works (data flow, algorithms, implementation)
- **Why** design decisions were made
- **How to use** it (usage examples, troubleshooting)

The system is designed to be:
- **Modular**: Each component is independent
- **Extensible**: Easy to add new features or models
- **Robust**: Handles edge cases and errors gracefully
- **Documented**: Clear code and comprehensive docs

For questions or issues, refer to individual module docstrings or this documentation.

