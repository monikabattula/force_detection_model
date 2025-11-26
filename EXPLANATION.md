# Detailed Explanation: Why Preprocessing is Necessary

## Overview

This document explains why preprocessing is critical for the force detection model and how each step contributes to model performance.

## 1. Why Preprocessing is Essential

### Raw IMU Data Issues

IMU sensors produce raw data with several problems:

1. **Noise**: High-frequency electrical noise from sensors
2. **Gravity**: Accelerometer always includes 9.8 m/s² gravity component
3. **Drift**: Gyroscope accumulates errors over time
4. **Outliers**: Sensor glitches, motion artifacts, electromagnetic interference
5. **Inconsistent Sampling**: Different sensors may sample at different rates
6. **Missing Data**: Gaps in data collection

**Without preprocessing**, these issues would:
- Create false features (noise mistaken for force signals)
- Mask real force patterns (gravity dominates accelerometer)
- Reduce model accuracy (outliers confuse the model)
- Make features incomparable (different sampling rates)

## 2. Preprocessing Steps Explained

### Step 1: Outlier Removal (Z-score Method)

**What it does:**
- Detects values that are >3 standard deviations from the median
- Replaces outliers with median value

**Why needed:**
- Sensor glitches create spikes that don't represent real force
- Outliers can dominate feature calculations
- Example: A single 100g spike in 9.8g gravity data would create false "high force" features

**Impact:**
- Removes ~1-5% of data points
- Prevents false high-force detections
- Makes features more robust

### Step 2: Lowpass Filtering (20 Hz cutoff)

**What it does:**
- Removes frequencies above 20 Hz using Butterworth filter
- Keeps only low-frequency components

**Why needed:**
- Force application on skin is typically <20 Hz
- High-frequency noise (>20 Hz) doesn't represent force
- Electrical noise, vibrations, and sensor artifacts are high-frequency

**Impact:**
- Reduces noise by ~50-70%
- Preserves force-related signals
- Makes features more stable

### Step 3: Highpass Filtering (0.5 Hz cutoff)

**What it does:**
- Removes frequencies below 0.5 Hz (DC component)
- Removes gravity and slow drift

**Why needed:**
- Accelerometer always includes 9.8 m/s² gravity
- Gravity is constant (0 Hz) and doesn't indicate force
- Slow drift from gyroscope is also low-frequency

**Impact:**
- Removes gravity component
- Focuses on force-induced acceleration changes
- Critical for accurate force detection

### Step 4: Resampling

**What it does:**
- Resamples all sensors to uniform 100 Hz rate
- Interpolates missing values

**Why needed:**
- Different sensors may sample at different rates
- Features need consistent time windows
- Missing data creates gaps in feature extraction

**Impact:**
- Ensures all features use same time base
- Enables proper windowing for feature extraction
- Makes data comparable across sensors

### Step 5: Synchronization

**What it does:**
- Aligns IMU data with Phone force data by timestamp
- Finds overlapping time ranges

**Why needed:**
- IMU and Phone data must be time-aligned for training
- Features need corresponding force labels
- Different devices may have clock drift

**Impact:**
- Enables supervised learning (features → labels)
- Ensures features correspond to correct force values
- Critical for model training

## 3. Feature Extraction Metrics

### Why Multiple Metrics?

Different force applications create different signal patterns:

1. **Light touch**: Low magnitude, high frequency
2. **Firm press**: High magnitude, low frequency
3. **Rubbing**: Moderate magnitude, medium frequency, high correlation
4. **Impact**: Sudden spike, high jerk, high gradient

**Single metric can't capture all patterns**, so we use:

#### Statistical Features
- **Mean/Median**: Average force level
- **Std/Variance**: Force variability
- **Skewness**: Asymmetry (one-sided force)
- **Kurtosis**: Peakiness (impact vs. sustained)

#### Frequency Features
- **Dominant frequency**: Primary oscillation rate
- **Spectral energy**: Total signal power
- **Band power**: Energy in different frequency ranges
  - Low (0-5 Hz): Slow force changes
  - Mid (5-15 Hz): Moderate force changes
  - High (>15 Hz): Fast vibrations

#### Time Domain Features
- **Zero crossing rate**: Oscillation frequency
- **Peak count**: Number of force peaks
- **Jerk**: Rate of force change (indicates sudden applications)

#### Correlation Features
- **Cross-axis correlation**: How axes move together
  - High correlation: Uniform force
  - Low correlation: Asymmetric force

#### Force-Specific Features
- **Impact score**: Detects sudden force applications
- **Acc-Gyr ratio**: Distinguishes translation vs. rotation

## 4. Comfort Threshold Determination

### Why Multiple Methods?

No single method is perfect:

1. **Percentile method**: Assumes most data is comfortable (may not be true)
2. **Stress method**: Requires stress data (may not always be available)
3. **Gradient method**: Only detects sudden changes (misses sustained discomfort)
4. **Anomaly method**: May flag normal but unusual patterns

**Combining methods:**
- More robust to outliers
- Works even if one method fails
- Provides confidence bounds
- Adapts to different data distributions

### How Threshold is Used

```
Force Value → Compare to Threshold → Comfort Level

If Force <= 0.6 × Threshold:
    → "Comfortable"
    
If 0.6 × Threshold < Force <= 0.85 × Threshold:
    → "Moderate"
    
If Force > 0.85 × Threshold:
    → "Uncomfortable"
```

**Why these zones?**
- 60%: Conservative estimate of comfort
- 85%: Upper bound of moderate discomfort
- Above 85%: Likely uncomfortable

## 5. Model Architecture

### Why Random Forest?

1. **Handles many features**: 200+ features easily
2. **Non-linear**: Captures complex force patterns
3. **Feature importance**: Shows which metrics matter most
4. **Robust**: Handles missing values and outliers
5. **Fast training**: Suitable for 2-day timeline

### Regression vs. Classification

- **Regression**: Predicts exact force value (more precise)
- **Classification**: Predicts force category (simpler, may be sufficient)

For comfort threshold, regression is preferred because:
- Threshold needs continuous values
- Can classify after regression
- More informative predictions





