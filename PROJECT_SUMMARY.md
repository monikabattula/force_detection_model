# Project Summary: Force Detection Model

## What Was Built

A complete machine learning pipeline to:
1. **Differentiate between different forces** applied on the skin using IMU sensor data
2. **Extract multiple metrics** (200+ features) that capture force characteristics
3. **Train a model** to predict force from IMU features
4. **Determine comfort thresholds** using multiple complementary methods

## Project Structure

```
force_detection_model/
├── src/
│   ├── data_loader.py          # Loads IMU and Phone CSV files
│   ├── preprocessing.py        # Cleans and filters IMU data
│   ├── feature_extraction.py   # Extracts 200+ features from IMU
│   ├── model.py                # Random Forest model for force prediction
│   └── comfort_threshold.py    # Determines comfort thresholds
├── main.py                     # Main execution script
├── requirements.txt            # Python dependencies
├── README.md                   # Full documentation
├── QUICKSTART.md              # Quick start guide
├── EXPLANATION.md              # Detailed explanations
└── PROJECT_SUMMARY.md          # This file
```

## Key Components

### 1. Data Loading (`data_loader.py`)
- Discovers IMU CSV files from `Actual Experimets 2/`
- Discovers Phone CSV files from `Phone_10-24-2025/`
- Handles different sensor types (ACC, GYR, MAG)
- Organizes data for processing

### 2. Preprocessing (`preprocessing.py`)
**Why necessary?** Raw IMU data has:
- Noise (high-frequency electrical noise)
- Gravity (9.8 m/s² in accelerometer)
- Outliers (sensor glitches)
- Inconsistent sampling rates

**What it does:**
- Removes outliers (Z-score method)
- Lowpass filter (20 Hz) - removes noise
- Highpass filter (0.5 Hz) - removes gravity
- Resamples to 100 Hz uniform rate
- Synchronizes IMU and Phone data

**Result:** Clean, aligned data ready for feature extraction

### 3. Feature Extraction (`feature_extraction.py`)
Extracts **200+ features** per time window:

**Statistical Features** (14 per axis):
- Mean, Std, Variance, Min, Max, Range
- Median, Quartiles, IQR
- Skewness, Kurtosis, RMS, MAD

**Frequency Features** (8 per axis):
- Dominant frequency
- Spectral centroid, spread, energy, entropy
- Power in low/mid/high bands

**Time Domain Features** (7 per axis):
- Zero crossing rate
- Peak count, mean, std
- Autocorrelation
- Rate of change metrics

**Correlation Features** (6 per sensor):
- Cross-axis correlations (xy, xz, yz)
- Variance ratios

**Force-Specific Features** (8):
- Jerk (rate of acceleration change)
- Impact score
- Gyroscope magnitude
- Acc-Gyr ratio

**Total:** ~200+ features that capture different aspects of force application

### 4. Model (`model.py`)
- **Random Forest** (regression or classification)
- Handles missing values
- Feature scaling
- Cross-validation
- Feature importance analysis

### 5. Comfort Threshold (`comfort_threshold.py`)
**How thresholds are determined:**

Uses **5 complementary methods**:

1. **Percentile-Based (30% weight)**
   - 85th percentile of force distribution
   - Assumes comfortable forces are in lower percentiles

2. **Stress-Based (30% weight)**
   - 80th percentile of MeanStress
   - Based on skin biomechanics

3. **Gradient-Based (20% weight)**
   - 90th percentile of force change rate
   - Detects sudden force changes

4. **Anomaly Detection (20% weight)**
   - Isolation Forest detects unusual patterns
   - 90th percentile of normal forces

5. **Combined Threshold (RECOMMENDED)**
   - Weighted average of all methods
   - More robust than individual methods

**Comfort Zones:**
- Comfortable: ≤ 60% of threshold
- Moderate: 60-85% of threshold
- Uncomfortable: > 85% of threshold

## How to Use

### Installation
```bash
cd ~/force_detection_model
pip install -r requirements.txt
```

### Run
```bash
python main.py
```

### Customize
```bash
python main.py \
    --imu_path ~/Downloads/Actual\ Experimets\ 2 \
    --phone_path ~/Downloads/Phone_10-24-2025 \
    --output_dir ./results \
    --window_size 100 \
    --sampling_rate 100.0
```

## Output Files

1. **extracted_features.csv**: All extracted features
2. **force_detection_model.pkl**: Trained model
3. **comfort_thresholds.txt**: Threshold values and explanation

## Why Preprocessing is Necessary

**Without preprocessing:**
- Noise creates false features
- Gravity masks real force signals
- Outliers confuse the model
- Inconsistent sampling makes features incomparable

**With preprocessing:**
- Clean signals reveal real force patterns
- Features are comparable and meaningful
- Model accuracy improves significantly


## Comfort Threshold Explanation

The threshold determination uses multiple methods because:
- No single method is perfect
- Combining methods is more robust
- Provides confidence bounds
- Adapts to different data distributions

The **combined threshold** is recommended because it:
- Uses all available information
- Is less sensitive to outliers
- Works even if one method fails
- Provides the most reliable estimate

## Next Steps

1. **Run the model**: `python main.py`
2. **Review features**: Check `extracted_features.csv`
3. **Check thresholds**: Read `comfort_thresholds.txt`
4. **Validate**: Test on new data
5. **Adjust**: Tune parameters based on results

## Questions Answered

### Q: Is preprocessing necessary?
**A: Yes, absolutely.** Raw IMU data is too noisy and contains gravity, outliers, and inconsistencies. Preprocessing is essential for accurate feature extraction and model performance.

### Q: How are thresholds determined?
**A: Using 5 complementary methods** (percentile, stress, gradient, anomaly, combined). Each method has strengths/weaknesses. The combined threshold is most robust.

### Q: What metrics differentiate forces?
**A: 200+ features** including statistical, frequency, time-domain, correlation, and force-specific metrics. Different force types create different patterns in these metrics.

### Q: Can this work in 2 days?
**A: Yes.** The pipeline is designed for efficiency. Day 1: data pipeline. Day 2: model and analysis.

## Support

- **README.md**: Full documentation
- **QUICKSTART.md**: Quick start guide
- **EXPLANATION.md**: Detailed explanations
- Code comments: Inline documentation in each module


