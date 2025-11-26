# Quick Start Guide

## Installation (5 minutes)

```bash
cd ~/force_detection_model
pip install -r requirements.txt
```

## Run the Model (10 minutes)

```bash
python main.py
```

This will:
1. Load all IMU and Phone data
2. Preprocess the data
3. Extract features
4. Train the model (if labels available)
5. Determine comfort thresholds
6. Save results to `./results/`

## Understanding the Output

### 1. Features (`extracted_features.csv`)
Contains ~200+ features per time window extracted from IMU data.

### 2. Model (`force_detection_model.pkl`)
Trained Random Forest model that can predict force from IMU features.

### 3. Thresholds (`comfort_thresholds.txt`)
Comfort threshold values and detailed explanation of how they were determined.

## Comfort Threshold Explanation

The **combined threshold** is calculated using 5 methods:

1. **Percentile (30% weight)**: 85th percentile of force distribution
2. **Stress-based (30% weight)**: 80th percentile of stress values
3. **Gradient (20% weight)**: 90th percentile of force change rate
4. **Anomaly (20% weight)**: Isolation Forest detects unusual patterns

**Why this approach?**
- No single method is perfect
- Combining methods is more robust
- Weights can be adjusted based on domain knowledge
- Provides confidence in threshold determination

## Customization

### Adjust Threshold Percentiles

Edit `src/comfort_threshold.py`:
```python
threshold_determiner = ComfortThresholdDeterminer(
    percentile_threshold=0.85,      # 85th percentile
    stress_threshold_percentile=0.80,  # 80th percentile
    gradient_threshold_percentile=0.90  # 90th percentile
)
```

### Change Window Size

```bash
python main.py --window_size 200  # Larger windows = more features but less temporal resolution
```

### Use Classification Instead of Regression

```bash
python main.py --model_type classification
```

## Troubleshooting

**Problem**: "No IMU data found"
- Check path: `~/Downloads/Actual Experimets 2/`
- Ensure CSV files end with `_imu.csv`

**Problem**: "No features extracted"
- Check if IMU data has valid timestamps
- Ensure data has ACC, GYR, or MAG sensor types

**Problem**: "Model not training"
- Ensure phone data has `force_normal` column
- Check if force values are positive and valid

## Next Steps

1. Review `extracted_features.csv` to understand what features are extracted
2. Check `comfort_thresholds.txt` for threshold explanation
3. Use the model for predictions on new data
4. Adjust thresholds based on your specific use case


