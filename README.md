# Force Detection Model for Skin Contact

This project implements a machine learning model to differentiate between different forces applied on the skin and determine comfort thresholds.

## Overview

The model uses IMU (Inertial Measurement Unit) sensor data to extract features that correlate with force application. It combines:
- **IMU Data**: Accelerometer, Gyroscope, and Magnetometer readings
- **Phone Sensor Data**: Force measurements (Fn, Ft), stress, strain, and other biomechanical parameters

## Project Structure

```
force_detection_model/
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Data loading and organization
│   ├── preprocessing.py        # IMU data preprocessing pipeline
│   ├── feature_extraction.py   # Feature extraction from IMU data
│   ├── model.py                # ML model for force prediction
│   └── comfort_threshold.py    # Comfort threshold determination
├── main.py                     # Main execution script
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Installation

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Ensure data files are in the correct locations:**
   - IMU data: `~/Downloads/Actual Experimets 2/`
   - Phone data: `~/Downloads/Phone_10-24-2025/`

## Usage

### Basic Usage

```bash
python main.py
```

### Advanced Usage

```bash
python main.py \
    --imu_path ~/Downloads/Actual\ Experimets\ 2 \
    --phone_path ~/Downloads/Phone_10-24-2025 \
    --output_dir ./results \
    --model_type regression \
    --window_size 100 \
    --sampling_rate 100.0
```

### Command Line Arguments

- `--imu_path`: Path to IMU data directory (default: `~/Downloads/Actual Experimets 2`)
- `--phone_path`: Path to Phone data directory (default: `~/Downloads/Phone_10-24-2025`)
- `--output_dir`: Output directory for results (default: `./results`)
- `--model_type`: Model type - 'regression' or 'classification' (default: 'regression')
- `--window_size`: Window size for feature extraction (default: 100)
- `--sampling_rate`: Target sampling rate in Hz (default: 100.0)

## Workflow

### 1. Data Loading (`data_loader.py`)

- Discovers and loads IMU CSV files (ACC, GYR, MAG data)
- Loads Phone timeseries and POI (Point of Interest) data
- Organizes data for processing

### 2. Preprocessing (`preprocessing.py`)

**Why preprocessing is necessary:**

1. **Noise Reduction**: IMU sensors are noisy. Lowpass filtering removes high-frequency noise.
2. **Gravity Removal**: Accelerometer includes gravity component. Highpass filtering removes DC component.
3. **Outlier Removal**: Sensor glitches and artifacts are removed using Z-score method.
4. **Resampling**: Different sensors may have different sampling rates. Resampling ensures uniform rate.
5. **Synchronization**: IMU and Phone data need to be time-aligned for proper feature-label pairing.

**Preprocessing steps:**
- Outlier detection and removal (Z-score method)
- Lowpass filtering (20 Hz cutoff) - removes high-frequency noise
- Highpass filtering (0.5 Hz cutoff) - removes gravity/DC component
- Resampling to target sampling rate (100 Hz)
- Synchronization with phone data

### 3. Feature Extraction (`feature_extraction.py`)

Extracts **multiple metrics** from IMU data to differentiate forces:

#### Statistical Features (per axis):
- Mean, Std, Variance, Min, Max, Range
- Median, Quartiles (Q25, Q75), IQR
- Skewness, Kurtosis
- RMS (Root Mean Square)
- MAD (Median Absolute Deviation)

#### Frequency Domain Features:
- Dominant frequency
- Spectral centroid, spread, energy, entropy
- Power in low (0-5 Hz), mid (5-15 Hz), high (>15 Hz) bands

#### Time Domain Features:
- Zero crossing rate
- Peak count, mean, std
- Autocorrelation
- Rate of change (mean, std, max of derivatives)

#### Correlation Features:
- Cross-axis correlations (xy, xz, yz)
- Variance ratios between axes

#### Force-Specific Features:
- **Jerk** (rate of change of acceleration) - indicates force changes
- **Impact score** - detects sudden force applications
- **Gyroscope magnitude** - rotation indicates different force application
- **Acc-Gyr ratio** - combined metric

**Total features**: ~200+ features per window

### 4. Model Training (`model.py`)

- Uses **Random Forest** (regression or classification)
- Handles missing values and feature scaling
- Provides feature importance analysis
- Cross-validation for robust evaluation

### 5. Comfort Threshold Determination (`comfort_threshold.py`)

**How thresholds are determined:**

The comfort threshold uses **5 complementary methods**:

#### Method 1: Percentile-Based Threshold
- Uses statistical percentiles (85th percentile by default)
- Assumes comfortable forces are in lower percentiles
- Removes outliers using IQR for robustness

#### Method 2: Stress-Strain Based Threshold
- Uses MeanStress from phone sensor data
- Based on skin biomechanics (stress indicates tissue response)
- Uses 80th percentile of stress distribution

#### Method 3: Gradient-Based Threshold
- Based on rate of change of force (gradients)
- Sudden force changes may indicate discomfort
- Uses 90th percentile of gradient distribution

#### Method 4: Anomaly Detection Threshold
- Uses Isolation Forest to detect unusual force patterns
- Unusual patterns may correlate with discomfort
- Threshold = 90th percentile of normal (non-anomalous) forces

#### Method 5: Combined Threshold (RECOMMENDED)
- Weighted average of all methods
- Weights: Percentile (30%), Stress (30%), Gradient (20%), Anomaly (20%)
- More robust than individual methods

**Comfort Zones:**
- **Comfortable**: Force ≤ 60% of threshold
- **Moderate**: 60% < Force ≤ 85% of threshold
- **Uncomfortable**: Force > 85% of threshold

## Output Files

After execution, the following files are created in the output directory:

1. **extracted_features.csv**: All extracted features from IMU data
2. **force_detection_model.pkl**: Trained model (if labels available)
3. **comfort_thresholds.txt**: Threshold values and explanation

## Example Output

```
Comfort Thresholds:
  percentile_threshold: 2.8543
  stress_threshold: 1850.2341
  gradient_threshold: 0.1234
  anomaly_threshold: 2.9123
  combined_threshold: 2.8765  (RECOMMENDED)

Comfort Zones:
- Comfortable: Force <= 1.7259
- Moderate: 1.7259 < Force <= 2.4450
- Uncomfortable: Force > 2.4450
```

## Data Requirements

### IMU Data Format:
- CSV files with columns: `timestamp_ms, type, x, y, z`
- Types: ACC (Accelerometer), GYR (Gyroscope), MAG (Magnetometer)

### Phone Data Format:
- Timeseries CSV with columns including: `Time, Fn, Ft, MeanStress, MeanStrain, ...`
- POI CSV with point of interest data

## Troubleshooting

1. **No features extracted**: Check if IMU data has valid timestamps and sensor readings
2. **Model not training**: Ensure phone data has 'force_normal' column with valid values
3. **Synchronization issues**: Check if IMU and Phone data have overlapping time ranges

## Time Estimate

For a 2-day timeline:
- **Day 1**: Data exploration, preprocessing, feature extraction
- **Day 2**: Model training, threshold determination, validation, documentation

## Future Improvements

1. Deep learning models (LSTM, CNN) for temporal patterns
2. Real-time prediction pipeline
3. User-specific threshold calibration
4. Integration with haptic feedback systems

## Contact

For questions or issues, please refer to the code documentation in each module.


