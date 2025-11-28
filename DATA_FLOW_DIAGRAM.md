# Data Flow Diagram - Force Detection Model

## Complete System Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           INPUT DATA SOURCES                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────────────┐          ┌──────────────────────┐                │
│  │   IMU Data Files     │          │   Phone Data Files  │                │
│  │   (*_imu.csv)        │          │   (*timeseries.csv) │                │
│  │                      │          │   (*poiData.csv)    │                │
│  │  Columns:            │          │                      │                │
│  │  - timestamp_ms      │          │  Columns:           │                │
│  │  - type (ACC/GYR/MAG)│          │  - Time             │                │
│  │  - x, y, z           │          │  - Fn, Ft           │                │
│  │                      │          │  - MeanStress       │                │
│  │                      │          │  - MeanStrain       │                │
│  └──────────────────────┘          └──────────────────────┘                │
│           │                                    │                            │
└───────────┼────────────────────────────────────┼────────────────────────────┘
            │                                    │
            ▼                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         STEP 1: DATA LOADING                                │
│                        (data_loader.py)                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  DataLoader.load_all_data()                                                 │
│  │                                                                          │
│  ├─> discover_files()                                                       │
│  │   ├─> Scans IMU directory for *_imu.csv                                  │
│  │   └─> Scans Phone directory for *timeseries*.csv, *poiData*.csv         │
│  │                                                                          │
│  ├─> load_imu_file()                                                        │
│  │   ├─> Reads CSV file                                                     │
│  │   ├─> Separates by type: ACC, GYR, MAG                                  │
│  │   ├─> Converts timestamp_ms → timestamp_s                               │
│  │   └─> Returns: {'ACC': DataFrame, 'GYR': DataFrame, 'MAG': DataFrame}  │
│  │                                                                          │
│  ├─> load_phone_timeseries()                                                 │
│  │   ├─> Reads CSV file                                                     │
│  │   ├─> Cleans NaN values                                                  │
│  │   └─> Returns: DataFrame with Time, Fn, Ft, MeanStress, ...              │
│  │                                                                          │
│  └─> Returns: (imu_data_list, phone_timeseries_list, phone_poi_list)       │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      STEP 2: PREPROCESSING                                   │
│                     (preprocessing.py)                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  IMUPreprocessor.preprocess_imu_data()                                       │
│  │                                                                          │
│  ├─> remove_outliers()                                                      │
│  │   └─> Z-score method: |data - median| / std > 3.0 → replace with median │
│  │                                                                          │
│  ├─> resample_data()                                                        │
│  │   └─> Resamples to uniform 100 Hz (0.01s intervals)                    │
│  │                                                                          │
│  ├─> apply_lowpass_filter()                                                  │
│  │   └─> Butterworth filter, 20 Hz cutoff → removes high-frequency noise   │
│  │                                                                          │
│  ├─> apply_highpass_filter()                                                │
│  │   └─> Butterworth filter, 0.5 Hz cutoff → removes gravity/DC component │
│  │                                                                          │
│  ├─> remove_gravity()                                                      │
│  │   └─> Highpass filter on accelerometer → removes gravity component     │
│  │                                                                          │
│  └─> Returns: Cleaned, filtered IMU data                                   │
│                                                                              │
│  IMUPreprocessor.synchronize_with_phone_data()                               │
│  │                                                                          │
│  ├─> Normalizes timestamps (both start from 0)                              │
│  ├─> Finds overlapping time range                                           │
│  └─> Filters both datasets to common time window                           │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 3: FEATURE EXTRACTION                               │
│                   (feature_extraction.py)                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  FeatureExtractor.extract_features()                                        │
│  │                                                                          │
│  ├─> Sliding Window Approach:                                              │
│  │   ├─> Window size: 100 samples (1 second at 100 Hz)                     │
│  │   ├─> Overlap: 50% (step size = 50 samples)                             │
│  │   └─> For each window, extract features:                                 │
│  │                                                                          │
│  ├─> extract_statistical_features()                                         │
│  │   └─> Mean, Std, Var, Min, Max, Range, Median, Q25, Q75, IQR,           │
│  │       Skewness, Kurtosis, RMS, MAD                                      │
│  │       (14 features × 3 axes × 3 sensors = 126 features)                │
│  │                                                                          │
│  ├─> extract_frequency_features()                                           │
│  │   └─> FFT analysis: Dominant freq, Spectral centroid/spread/energy/    │
│  │       entropy, Power in bands (low/mid/high)                            │
│  │       (~10 features × 3 axes × 3 sensors = 90 features)                │
│  │                                                                          │
│  ├─> extract_time_domain_features()                                         │
│  │   └─> Zero crossing rate, Peak count/mean/std, Autocorrelation,        │
│  │       Rate of change (derivatives)                                       │
│  │       (~8 features × 3 axes × 3 sensors = 72 features)                 │
│  │                                                                          │
│  ├─> extract_correlation_features()                                         │
│  │   └─> Cross-axis correlations (xy, xz, yz), Variance ratios            │
│  │       (~6 features × 3 sensors = 18 features)                          │
│  │                                                                          │
│  ├─> Force-specific features                                                │
│  │   └─> Jerk, Impact score, Gyro magnitude, Acc-Gyr ratio                 │
│  │       (~10 features)                                                     │
│  │                                                                          │
│  └─> Returns: DataFrame with ~386 features per window                       │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      STEP 4: MODEL TRAINING                                  │
│                     (model.py / comfort_classifier.py)                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────┐    │
│  │  OPTION A: Regression Model (ForceDetectionModel)                  │    │
│  └────────────────────────────────────────────────────────────────────┘    │
│  │                                                                          │
│  ├─> Prepare Data:                                                          │
│  │   ├─> X = features (all feature columns)                                │
│  │   ├─> y = force_normal (labels)                                          │
│  │   └─> Remove invalid labels (NaN, <= 0)                                 │
│  │                                                                          │
│  ├─> Train/Test Split (80/20):                                            │
│  │   └─> X_train, X_test, y_train, y_test                                  │
│  │                                                                          │
│  ├─> Feature Scaling:                                                      │
│  │   └─> StandardScaler: (x - mean) / std                                   │
│  │                                                                          │
│  ├─> Train Random Forest Regressor:                                        │
│  │   ├─> n_estimators=100 (100 trees)                                      │
│  │   ├─> max_depth=20                                                       │
│  │   └─> model.fit(X_train_scaled, y_train)                                │
│  │                                                                          │
│  ├─> Evaluate:                                                              │
│  │   ├─> MSE, MAE, R²                                                      │
│  │   └─> Cross-validation                                                  │
│  │                                                                          │
│  └─> Save: force_detection_model.pkl                                       │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────┐    │
│  │  OPTION B: Binary Classifier (ComfortClassifier)                    │    │
│  └────────────────────────────────────────────────────────────────────┘    │
│  │                                                                          │
│  ├─> Create Binary Labels:                                                 │
│  │   ├─> Determine comfort threshold                                       │
│  │   ├─> comfort_zone = threshold * 0.85                                    │
│  │   └─> labels = (force > comfort_zone).astype(int)                      │
│  │       (0 = Comfortable, 1 = Uncomfortable)                              │
│  │                                                                          │
│  ├─> Train/Test Split (80/20):                                             │
│  │                                                                          │
│  ├─> Feature Scaling:                                                      │
│  │                                                                          │
│  ├─> Train Random Forest Classifier:                                       │
│  │   ├─> n_estimators=100                                                  │
│  │   ├─> class_weight='balanced' (handle imbalance)                       │
│  │   └─> model.fit(X_train_scaled, y_train)                                │
│  │                                                                          │
│  ├─> Evaluate:                                                              │
│  │   ├─> Accuracy, F1-Score, ROC-AUC                                       │
│  │   ├─> Confusion Matrix                                                  │
│  │   └─> Classification Report                                            │
│  │                                                                          │
│  └─> Save: comfort_classifier.pkl                                          │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                  STEP 5: COMFORT THRESHOLD DETERMINATION                     │
│                     (comfort_threshold.py)                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ComfortThresholdDeterminer.determine_thresholds()                          │
│  │                                                                          │
│  ├─> Method 1: Percentile-Based                                            │
│  │   ├─> Remove outliers (IQR method)                                      │
│  │   └─> threshold = 85th percentile of force distribution                 │
│  │                                                                          │
│  ├─> Method 2: Stress-Based                                                │
│  │   └─> threshold = 80th percentile of MeanStress                         │
│  │                                                                          │
│  ├─> Method 3: Gradient-Based                                               │
│  │   ├─> Calculate force gradients (rate of change)                        │
│  │   └─> threshold = 90th percentile of gradient magnitude                │
│  │                                                                          │
│  ├─> Method 4: Anomaly Detection                                            │
│  │   ├─> Isolation Forest to detect unusual patterns                        │
│  │   └─> threshold = 90th percentile of normal forces                     │
│  │                                                                          │
│  ├─> Method 5: Combined (RECOMMENDED)                                       │
│  │   └─> Weighted average:                                                  │
│  │       0.30 × percentile + 0.30 × stress +                               │
│  │       0.20 × gradient + 0.20 × anomaly                                  │
│  │                                                                          │
│  └─> Comfort Zones:                                                        │
│      ├─> Comfortable: Force ≤ 60% of threshold                             │
│      ├─> Moderate: 60% < Force ≤ 85% of threshold                           │
│      └─> Uncomfortable: Force > 85% of threshold                           │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                            OUTPUT FILES                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────┐    │
│  │  extracted_features.csv                                            │    │
│  │  - All extracted features for each window                          │    │
│  │  - Columns: window_start, window_end, feature1, ..., force_normal │    │
│  │  - Size: ~16 MB (2,324 windows × 386 features)                     │    │
│  └────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────┐    │
│  │  force_detection_model.pkl                                         │    │
│  │  - Trained Random Forest Regressor                                 │    │
│  │  - Feature scaler                                                  │    │
│  │  - Feature names                                                   │    │
│  │  - Size: ~4 MB                                                      │    │
│  └────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────┐    │
│  │  comfort_classifier.pkl                                            │    │
│  │  - Trained Random Forest Classifier                                │    │
│  │  - Feature scaler                                                  │    │
│  │  - Comfort threshold                                               │    │
│  │  - Size: ~2 MB                                                      │    │
│  └────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────┐    │
│  │  comfort_thresholds.txt                                            │    │
│  │  - Threshold values (all 5 methods)                                 │    │
│  │  - Combined threshold (recommended)                               │    │
│  │  - Comfort zones                                                    │    │
│  │  - Detailed explanations                                            │    │
│  └────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Simplified Flow (One-Liner)

```
CSV Files → Load → Preprocess → Extract Features → Train Model → Determine Thresholds → Save Results
```

---

## Data Transformation at Each Step

### Input Data
```
IMU CSV: timestamp_ms, type, x, y, z
Phone CSV: Time, Fn, Ft, MeanStress, MeanStrain
```

### After Loading
```
IMU: {'ACC': DataFrame, 'GYR': DataFrame, 'MAG': DataFrame}
Phone: DataFrame with Time, Fn, Ft, MeanStress, ...
```

### After Preprocessing
```
IMU: Cleaned, filtered, resampled to 100 Hz, synchronized
Phone: Time-aligned with IMU data
```

### After Feature Extraction
```
Features DataFrame: window_start, window_end, 386 features, force_normal (label)
```

### After Model Training
```
Trained Model: Random Forest (regression or classification)
Metrics: MSE/MAE/R² or Accuracy/F1/ROC-AUC
```

### After Threshold Determination
```
Thresholds: percentile, stress, gradient, anomaly, combined
Comfort Zones: Comfortable, Moderate, Uncomfortable boundaries
```

### Final Output
```
.pkl files: Trained models (ready to use)
CSV file: All extracted features
TXT file: Threshold documentation
```

---

## Key Processing Steps

### Preprocessing Pipeline
```
Raw IMU Data
    ↓
[Remove Outliers] → Clean data
    ↓
[Resample to 100 Hz] → Uniform sampling
    ↓
[Lowpass Filter (20 Hz)] → Remove noise
    ↓
[Highpass Filter (0.5 Hz)] → Remove gravity
    ↓
[Synchronize with Phone] → Time-aligned
    ↓
Preprocessed Data
```

### Feature Extraction Pipeline
```
Preprocessed IMU Data
    ↓
[Sliding Window] → Windows of 100 samples
    ↓
[Statistical Features] → Mean, std, percentiles, ...
    ↓
[Frequency Features] → FFT analysis, spectral features
    ↓
[Time Domain Features] → Peaks, zero crossings, ...
    ↓
[Correlation Features] → Cross-axis correlations
    ↓
[Force-Specific Features] → Jerk, impact score, ...
    ↓
Feature Vector (386 features)
```

### Model Training Pipeline
```
Features + Labels
    ↓
[Train/Test Split] → 80% train, 20% test
    ↓
[Feature Scaling] → StandardScaler
    ↓
[Train Random Forest] → 100 trees
    ↓
[Evaluate] → Metrics (MSE/MAE/R² or Accuracy/F1)
    ↓
[Save Model] → .pkl file
```

---

## Decision Points

```
                    ┌─────────────────┐
                    │  Start Pipeline │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │  Load Data      │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │  Preprocess     │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ Extract Features│
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │  Has Labels?    │
                    └────┬────────────┘
                        │
            ┌───────────┴───────────┐
            │                       │
           YES                     NO
            │                       │
            ▼                       ▼
    ┌───────────────┐      ┌──────────────┐
    │ Train Model   │      │ Save Features│
    └───────┬───────┘      └──────────────┘
            │
            ▼
    ┌───────────────┐
    │ Determine     │
    │ Thresholds    │
    └───────┬───────┘
            │
            ▼
    ┌───────────────┐
    │ Save Results  │
    └───────────────┘
```

---

This diagram shows the complete flow from raw data to final results. Each step is modular and can be understood independently.

