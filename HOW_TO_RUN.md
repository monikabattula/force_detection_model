# How to Run the Force Detection Model

## 🚀 Quick Start

### Step 1: Install Dependencies

```bash
cd force_detection_model
pip install -r requirements.txt
```

### Step 2: Prepare Your Data

Ensure your data files are in the correct locations:
- **IMU data**: `~/Downloads/Actual Experimets 2/` (or specify with `--imu_path`)
- **Phone data**: `~/Downloads/Phone_10-24-2025/` (or specify with `--phone_path`)

**Data Format Required**:
- IMU files: `*_imu.csv` with columns: `timestamp_ms, type, x, y, z`
- Phone files: `*timeseries*.csv` with columns: `Time, Fn, Ft, MeanStress, ...`

### Step 3: Run the Model

```bash
# Basic usage (default settings)
python main.py
```

That's it! The model will:
1. Load your data
2. Preprocess it
3. Extract features
4. Train the model
5. Save results to `./results/`

---

## 📋 Running Options

### Option 1: Regression Model (Predicts Force Values)

```bash
python main.py --model_type regression
```

**Output**: Predicts continuous force values (e.g., 0.5, 1.2, 3.4)

**Results**:
- `force_detection_model.pkl` - Trained model
- Metrics: MSE, MAE, R²

---

### Option 2: Binary Classifier (Comfortable/Uncomfortable)

```bash
python main.py --model_type comfort_binary
```

**Output**: Predicts 0 (Comfortable) or 1 (Uncomfortable)

**Results**:
- `comfort_classifier.pkl` - Trained model
- Metrics: Accuracy, F1-Score, ROC-AUC

---

### Option 3: Custom Settings

```bash
python main.py \
    --imu_path ~/Downloads/Actual\ Experimets\ 2 \
    --phone_path ~/Downloads/Phone_10-24-2025 \
    --output_dir ./results \
    --model_type comfort_binary \
    --window_size 100 \
    --sampling_rate 100.0
```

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

## 📊 What Happens When You Run

```
Step 1: Loading data...
  ✓ Found 3 IMU files
  ✓ Found 3 Phone timeseries files
  ✓ Loaded 3 IMU datasets

Step 2: Preprocessing IMU data...
  ✓ Removing outliers
  ✓ Resampling to 100 Hz
  ✓ Applying filters
  ✓ Synchronizing with phone data

Step 3: Feature Extraction...
  ✓ Extracted features from 2324 windows
  ✓ Total features: 386

Step 4: Training model...
  ✓ Training on 2122 samples
  ✓ Calculating metrics
  ✓ Saving model

Step 5: Determining comfort thresholds...
  ✓ Calculating thresholds
  ✓ Defining comfort zones

Step 6: Testing predictions...
  ✓ Sample predictions displayed

Results saved to: results/
```

---

## 🎯 Using Trained Models for Predictions

### Method 1: Using Regression Model

```python
from src.model import ForceDetectionModel
import pandas as pd

# Load the trained model
model = ForceDetectionModel()
model.load('results/force_detection_model.pkl')

# Load your new data (must have same features as training)
new_data = pd.read_csv('your_new_imu_data.csv')

# Make predictions
force_predictions = model.predict(new_data)
print(force_predictions)
# Output: [0.5, 1.2, 3.4, 2.1, ...] - force values
```

### Method 2: Using Binary Classifier

```python
from src.comfort_classifier import ComfortClassifier
import pandas as pd

# Load the trained model
classifier = ComfortClassifier()
classifier.load('results/comfort_classifier.pkl')

# Load your new data
new_data = pd.read_csv('your_new_imu_data.csv')

# Make predictions
predictions = classifier.predict(new_data)
print(predictions)
# Output: [0, 0, 1, 0, ...] where 0=Comfortable, 1=Uncomfortable

# Get probabilities
probabilities = classifier.predict_proba(new_data)
print(probabilities)
# Output: [[0.95, 0.05], [0.87, 0.13], ...]
#         [prob_comfortable, prob_uncomfortable]
```

---

## 📁 Output Files

After running, you'll find these files in `./results/`:

1. **extracted_features.csv**
   - All extracted features
   - Size: ~16 MB
   - Contains: 2,324 windows × 386 features

2. **force_detection_model.pkl** (if regression)
   - Trained regression model
   - Size: ~4 MB
   - Use for force value predictions

3. **comfort_classifier.pkl** (if binary)
   - Trained binary classifier
   - Size: ~2 MB
   - Use for comfort classification

4. **comfort_thresholds.txt**
   - Threshold values
   - Comfort zone definitions
   - Methodology explanation

---

## 🧪 Testing Your Setup

Before running, verify your setup:

```bash
python test_setup.py
```

This checks:
- ✓ Required packages installed
- ✓ Project modules importable
- ✓ Data paths exist

---

## 📊 Viewing Complete Metrics

To see detailed metrics and predictions:

```bash
python detailed_metrics_and_predictions.py
```

This will show:
- Complete train/test metrics
- Error analysis
- Sample predictions
- Confusion matrices
- Classification reports

---

## 💡 Examples

### Example 1: Basic Run

```bash
# Simplest way to run
python main.py
```

### Example 2: Binary Classification Only

```bash
# Train only the binary classifier
python main.py --model_type comfort_binary
```

### Example 3: Custom Data Paths

```bash
# Use custom data locations
python main.py \
    --imu_path /path/to/your/imu/data \
    --phone_path /path/to/your/phone/data
```

### Example 4: Different Window Size

```bash
# Use larger windows (more samples per window)
python main.py --window_size 200
```

---

## ⚠️ Common Issues

### Issue: "No IMU data found!"
**Solution**: Check that `--imu_path` points to directory with `*_imu.csv` files

### Issue: "No features extracted"
**Solution**: Ensure IMU data has valid `timestamp_ms` and sensor readings

### Issue: "Model not training"
**Solution**: Check that phone data has `force_normal` column with valid values

### Issue: "Module not found"
**Solution**: Run `pip install -r requirements.txt`

---

## 🎓 Understanding the Output

### Regression Model Output
```
Training Metrics:
  train_mse: 0.3475
  train_mae: 0.4303
  train_r2: 0.9241  ← 92.41% accuracy on training data
  test_mse: 1.9767
  test_mae: 1.0175
  test_r2: 0.5879   ← 58.79% accuracy on test data
```

### Binary Classifier Output
```
Training Metrics:
  Train Accuracy: 0.9976  ← 99.76% accuracy on training data
  Test Accuracy: 0.8235   ← 82.35% accuracy on test data
  Test F1-Score: 0.8181   ← 81.81% F1-score
  Test ROC-AUC: 0.9335    ← 93.35% ROC-AUC (excellent!)
```

---

## 🔄 Complete Workflow

```
1. Prepare Data
   └──> Ensure CSV files are in correct locations

2. Run Training
   └──> python main.py --model_type comfort_binary

3. Check Results
   └──> View results/ directory

4. Use Model
   └──> Load .pkl file and make predictions

5. Evaluate
   └──> python detailed_metrics_and_predictions.py
```

---

## 📞 Quick Reference

**Train Model**:
```bash
python main.py --model_type comfort_binary
```

**Use Model**:
```python
from src.comfort_classifier import ComfortClassifier
classifier = ComfortClassifier()
classifier.load('results/comfort_classifier.pkl')
predictions = classifier.predict(new_data)
```

**View Metrics**:
```bash
python detailed_metrics_and_predictions.py
```

---

That's it! You're ready to run the model. 🚀

