# Complete List of Metrics Extracted from IMU Data

This document lists all metrics (features) extracted from IMU sensor data to differentiate between different forces applied on the skin.

## Overview

**Total Metrics: ~200+ features per time window**

Metrics are extracted for each sensor type (ACC, GYR, MAG) and each axis (x, y, z, magnitude).

---

## 1. Statistical Features (14 metrics per axis)

Extracted for each axis (x, y, z, magnitude) of each sensor (ACC, GYR, MAG).

### Basic Statistics
1. **mean** - Average value
2. **std** - Standard deviation (variability)
3. **var** - Variance
4. **min** - Minimum value
5. **max** - Maximum value
6. **range** - Difference between max and min

### Distribution Statistics
7. **median** - Middle value (50th percentile)
8. **q25** - 25th percentile (first quartile)
9. **q75** - 75th percentile (third quartile)
10. **iqr** - Interquartile range (Q75 - Q25)

### Shape Statistics
11. **skewness** - Asymmetry of distribution
   - Positive: right tail longer
   - Negative: left tail longer
   - Zero: symmetric
12. **kurtosis** - "Peakiness" of distribution
   - High: sharp peaks (impacts)
   - Low: flat distribution (sustained force)

### Energy Statistics
13. **rms** - Root Mean Square (overall signal strength)
14. **mad** - Median Absolute Deviation (robust measure of variability)

**Total per sensor**: 14 × 4 axes = 56 features  
**Total for 3 sensors**: 56 × 3 = 168 features

---

## 2. Frequency Domain Features (8 metrics per axis)

Extracted using Fast Fourier Transform (FFT) to analyze frequency content.

### Spectral Characteristics
1. **dominant_freq** - Frequency with highest power (primary oscillation rate)
2. **spectral_centroid** - "Center of mass" of frequency spectrum
   - Higher = more high-frequency content
3. **spectral_spread** - Spread of frequencies around centroid
   - Higher = more diverse frequencies
4. **spectral_energy** - Total energy in frequency domain
5. **spectral_entropy** - Measure of frequency distribution uniformity
   - Higher = more uniform distribution

### Band Power (Energy in frequency ranges)
6. **power_low** - Energy in 0-5 Hz band (slow force changes)
7. **power_mid** - Energy in 5-15 Hz band (moderate force changes)
8. **power_high** - Energy in >15 Hz band (fast vibrations/noise)

**Total per sensor**: 8 × 4 axes = 32 features  
**Total for 3 sensors**: 32 × 3 = 96 features

---

## 3. Time Domain Features (7 metrics per axis)

Analyzes temporal patterns in the signal.

### Oscillation Features
1. **zero_crossing_rate** - Rate at which signal crosses zero
   - Higher = more oscillations
   - Indicates frequency of force changes

### Peak Features
2. **num_peaks** - Number of peaks detected
3. **peak_mean** - Average peak magnitude
4. **peak_std** - Standard deviation of peak magnitudes

### Autocorrelation
5. **autocorr_first_peak** - First autocorrelation coefficient
   - Measures periodicity/repetition

### Rate of Change
6. **mean_diff** - Average rate of change (first derivative)
7. **std_diff** - Variability of rate of change
8. **max_diff** - Maximum rate of change
   - High values indicate sudden force changes

**Total per sensor**: 7 × 4 axes = 28 features  
**Total for 3 sensors**: 28 × 3 = 84 features

---

## 4. Correlation Features (6 metrics per sensor)

Analyzes relationships between x, y, z axes.

### Cross-Axis Correlations
1. **corr_xy** - Correlation between x and y axes
   - High = axes move together (uniform force)
   - Low = asymmetric force
2. **corr_xz** - Correlation between x and z axes
3. **corr_yz** - Correlation between y and z axes

### Variance Ratios
4. **var_ratio_xy** - Ratio of x variance to y variance
5. **var_ratio_xz** - Ratio of x variance to z variance
6. **var_ratio_yz** - Ratio of y variance to z variance

**Total for 3 sensors**: 6 × 3 = 18 features

---

## 5. Force-Specific Features (8 metrics)

Specialized features that directly relate to force application.

### Acceleration-Based (Jerk)
1. **jerk_mean** - Average rate of change of acceleration
   - High = sudden force changes
2. **jerk_std** - Variability of jerk
3. **jerk_max** - Maximum jerk (sudden impact)

### Impact Detection
4. **impact_score** - Detects sudden force applications
   - Ratio of max rolling std to mean rolling std
   - High = sudden impacts

### Gyroscope-Based
5. **gyr_magnitude_mean** - Average rotation magnitude
6. **gyr_magnitude_std** - Variability of rotation
7. **gyr_magnitude_max** - Maximum rotation

### Combined Metrics
8. **acc_gyr_ratio** - Ratio of acceleration to rotation
   - Distinguishes translation vs. rotation forces

**Total**: 8 features

---

## Summary by Category

| Category | Features per Sensor | Total Features |
|----------|-------------------|----------------|
| Statistical | 56 (14 × 4 axes) | 168 (3 sensors) |
| Frequency | 32 (8 × 4 axes) | 96 (3 sensors) |
| Time Domain | 28 (7 × 4 axes) | 84 (3 sensors) |
| Correlation | 6 | 18 (3 sensors) |
| Force-Specific | 8 | 8 |
| **TOTAL** | | **~374 features** |

*Note: Actual count may vary slightly based on available sensors and data quality.*

---

## How These Metrics Differentiate Forces

### Light Touch
- **Low**: mean, max, rms, spectral_energy
- **High**: zero_crossing_rate, power_high
- **Pattern**: High frequency, low magnitude

### Firm Press
- **High**: mean, max, rms, spectral_energy
- **Low**: zero_crossing_rate, power_high
- **Pattern**: Low frequency, high magnitude

### Rubbing Motion
- **High**: corr_xy, corr_xz, corr_yz (axes move together)
- **Moderate**: mean, std
- **Pattern**: High correlation, moderate magnitude

### Impact/Tap
- **High**: jerk_max, impact_score, kurtosis
- **High**: max_diff, power_high
- **Pattern**: Sudden spike, high kurtosis

### Sustained Force
- **Low**: std, var, zero_crossing_rate
- **High**: mean, median
- **Pattern**: Low variability, steady magnitude

---

## Feature Naming Convention

Features are named as: `{SENSOR}_{AXIS}_{METRIC}`

Examples:
- `ACC_x_mean` - Mean of accelerometer x-axis
- `GYR_magnitude_std` - Standard deviation of gyroscope magnitude
- `MAG_y_spectral_energy` - Spectral energy of magnetometer y-axis

Special features:
- `ACC_corr_xy` - Correlation between ACC x and y axes
- `jerk_mean` - Mean jerk (force-specific)
- `impact_score` - Impact detection score

---

## Usage in Model

1. **Feature Selection**: Model automatically selects most important features
2. **Feature Importance**: Random Forest provides importance scores
3. **Dimensionality**: ~200-374 features provide rich representation
4. **Redundancy**: Some features are correlated (handled by model)

---

## Notes

- Features are extracted from **sliding windows** (default: 100 samples)
- Windows have **50% overlap** for better temporal resolution
- Missing values are handled (filled with 0 or median)
- Features are **normalized** before model training


