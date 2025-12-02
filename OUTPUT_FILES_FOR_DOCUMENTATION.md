# Output Files for Documentation - Screenshot Guide

## 📸 Essential Outputs to Include in Your Document

Here are the key output files and screenshots you should include in your independent study document:

---

## 1. Model Training Outputs

### File: `main.py` output (when training models)

**What to Screenshot**:
- Data loading statistics
- Preprocessing progress
- Feature extraction counts
- Training metrics (train/test)
- Model evaluation results

**Where to Find**:
```bash
# Run this and screenshot the output
python3 main.py --model_type comfort_binary
```

**What It Shows**:
- Total samples loaded
- Training/test split
- Model performance metrics
- Feature importance (top features)

**Example Output Sections to Capture**:
```
✓ Loaded 2,324 feature windows
✓ Training samples: 1,697 (80%)
✓ Test samples: 425 (20%)

Training Metrics:
- Accuracy: 99.76%
- F1-Score: 99.76%
- ROC-AUC: 100.00%

Test Metrics:
- Accuracy: 82.35%
- F1-Score: 81.81%
- ROC-AUC: 93.35%
```

---

## 2. Model Comparison Results

### File: `model_comparison_results.txt` or console output

**What to Screenshot**:
- Comparison table showing all models
- Performance metrics for each model
- Best model analysis
- Confusion matrices

**Where to Find**:
```bash
# Run this and screenshot the output
python3 model_comparison.py
```

**What It Shows**:
- Random Forest vs Gradient Boosting vs SVM
- Accuracy, F1-Score, ROC-AUC for each
- Which model performs best

**Example Output Sections to Capture**:
```
====================================================================================================
  COMPARISON TABLE - ALL MODELS
====================================================================================================

Model                          Test Acc     Test F1      Test ROC-AUC
----------------------------------------------------------------------
Random Forest                  98.35%       98.35%        99.81%  ⭐
Gradient Boosting              98.12%       98.12%        99.81%
Support Vector Machine (SVM)   86.82%       86.46%        93.87%
```

---

## 3. Prediction Results

### File: `predictions_output.txt` or console output

**What to Screenshot**:
- Prediction statistics
- Comfort level distribution
- Sample predictions
- Accuracy on predictions

**Where to Find**:
```bash
# Run this and screenshot the output
python3 run_predictions.py
```

**What It Shows**:
- How many predictions were made
- Distribution of comfortable vs uncomfortable
- Sample actual vs predicted values

---

## 4. Detailed Metrics Output

### File: `detailed_metrics_and_predictions.py` output

**What to Screenshot**:
- Complete regression metrics
- Complete classification metrics
- Per-class performance
- Cross-validation results

**Where to Find**:
```bash
# Run this and screenshot the output
python3 detailed_metrics_and_predictions.py
```

**What It Shows**:
- All metrics in one place
- Train vs test comparison
- Detailed analysis

---

## 5. CSV Files (Tables)

### Files to Include as Tables:

1. **`results/model_comparison.csv`**
   - Model comparison data
   - Can be converted to a table in document

2. **`results/extracted_features.csv`** (sample rows)
   - Show feature structure
   - Include first few rows as example

---

## 📊 Recommended Screenshots for Each Section

### For Introduction Section:
- None needed (text only)

### For Analysis Section:
- Model comparison table (from `model_comparison.py` output)

### For Project Description Section:
- System architecture diagram (already in document)
- Code structure tree (already in document)

### For System Design Section:
- UML diagram (already in document)
- Data flow diagram (already in document)

### For Development Section:
- **Screenshot 1**: Model training output showing metrics
- **Screenshot 2**: Model comparison results table
- **Screenshot 3**: Prediction results output
- **Screenshot 4**: Feature importance output
- **Screenshot 5**: Confusion matrix (from comparison output)
- **Screenshot 6**: Detailed metrics output

### For Conclusion Section:
- Summary metrics table (can create from outputs)

---

## 🎯 How to Create Screenshots

### Step 1: Run the Scripts

```bash
# 1. Train models and get output
python3 main.py --model_type comfort_binary > training_output.txt

# 2. Run model comparison
python3 model_comparison.py > comparison_output.txt

# 3. Run predictions
python3 run_predictions.py > predictions_output.txt

# 4. Get detailed metrics
python3 detailed_metrics_and_predictions.py > metrics_output.txt
```

### Step 2: Take Screenshots

**For Terminal Output**:
1. Open the output file in a text editor
2. Select the relevant section
3. Take screenshot or copy formatted text

**For Console Output**:
1. Run the script in terminal
2. Scroll to relevant section
3. Take screenshot of terminal window

### Step 3: Format for Document

**Option 1: Screenshot Images**
- Save as PNG or JPG
- Insert into document
- Add captions like "Figure 1: Model Training Output"

**Option 2: Formatted Text Tables**
- Copy output text
- Format as table in document
- Add captions

---

## 📋 Specific Outputs to Capture

### 1. Training Output Screenshot

**What to Show**:
```
====================================================================================================
  TRAINING BINARY CLASSIFIER
====================================================================================================

Dataset Statistics:
- Total samples: 2,324
- Training samples: 1,697 (80%)
- Test samples: 425 (20%)
- Features: 386

Training Metrics:
- Accuracy: 99.76%
- Precision: 99.77%
- Recall: 99.76%
- F1-Score: 99.76%
- ROC-AUC: 100.00%

Test Metrics:
- Accuracy: 82.35%
- Precision: 82.99%
- Recall: 82.35%
- F1-Score: 81.81%
- ROC-AUC: 93.35%
```

### 2. Model Comparison Screenshot

**What to Show**:
```
Model                          Test Acc     Test F1      Test ROC-AUC    CV F1
-------------------------------------------------------------------------------
Random Forest                  98.35%       98.35%        99.81%         96.69% ± 1.47%
Gradient Boosting              98.12%       98.12%        99.81%         97.35% ± 1.25%
Support Vector Machine (SVM)   86.82%       86.46%        93.87%         85.83% ± 2.04%
```

### 3. Confusion Matrix Screenshot

**What to Show**:
```
Random Forest Confusion Matrix:
                Predicted
              Comfort (0)  Discomfort (1)
Actual Comfort (0)       251              3
Actual Discomfort (1)      4            167
```

### 4. Feature Importance Screenshot

**What to Show**:
```
Top 10 Most Important Features:
1. MAG_z_max: 22.42%
2. MAG_x_max: 4.58%
3. MAG_z_q75: 2.22%
4. MAG_y_q25: 1.93%
5. MAG_y_median: 1.91%
...
```

### 5. Prediction Results Screenshot

**What to Show**:
```
Prediction Statistics:
- Total predictions: 2,324
- Comfortable: 1,505 (64.76%)
- Uncomfortable: 819 (35.24%)
- Mean predicted force: 1.92
```

---

## 📁 Files You Should Have

### Output Text Files:
1. ✅ `training_output.txt` - Model training results
2. ✅ `model_comparison_results.txt` - Model comparison
3. ✅ `predictions_output.txt` - Prediction results
4. ✅ `metrics_output.txt` - Detailed metrics

### CSV Files (for tables):
1. ✅ `results/model_comparison.csv` - Comparison data
2. ✅ `results/extracted_features.csv` - Feature data (sample)

### Screenshots to Create:
1. 📸 Training metrics output
2. 📸 Model comparison table
3. 📸 Confusion matrices
4. 📸 Feature importance
5. 📸 Prediction statistics
6. 📸 Detailed metrics output

---

## 🎨 How to Format in Document

### For Screenshots:
```
**Figure 1: Model Training Output**

[Insert screenshot here]

This figure shows the training and test metrics for the binary classifier,
demonstrating 82.35% accuracy on the test set.
```

### For Tables:
```
**Table 1: Model Comparison Results**

[Insert table from CSV or formatted text]

This table compares the performance of Random Forest, Gradient Boosting,
and Support Vector Machine algorithms.
```

---

## ✅ Checklist

Before submitting, make sure you have:

- [ ] Screenshot of model training output
- [ ] Screenshot of model comparison results
- [ ] Screenshot of confusion matrices
- [ ] Screenshot of feature importance
- [ ] Screenshot of prediction results
- [ ] Table from model_comparison.csv
- [ ] Sample from extracted_features.csv (optional)
- [ ] All screenshots have captions
- [ ] All figures are referenced in text

---

## 🚀 Quick Commands to Generate All Outputs

```bash
# Navigate to project directory
cd /Users/battulamonika/force_detection_model

# 1. Generate training output
python3 main.py --model_type comfort_binary 2>&1 | tee training_output.txt

# 2. Generate comparison output
python3 model_comparison.py 2>&1 | tee comparison_output.txt

# 3. Generate prediction output
python3 run_predictions.py 2>&1 | tee predictions_output.txt

# 4. Generate detailed metrics
python3 detailed_metrics_and_predictions.py 2>&1 | tee metrics_output.txt
```

Then take screenshots of the relevant sections from these files!

---

**These outputs will make your document more complete and professional!** 📸

