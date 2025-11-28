# How to Run Model Comparison

## 🚀 Quick Start

### Step 1: Ensure Models Are Trained

First, make sure you have extracted features (this creates the data needed for comparison):

```bash
cd force_detection_model
python3 main.py --model_type comfort_binary
```

This will create `results/extracted_features.csv` which is needed for comparison.

### Step 2: Run Model Comparison

```bash
python3 model_comparison.py
```

That's it! The script will:
- Load your features
- Train 5 different models
- Compare their performance
- Save results to files

---

## 📊 What Models Are Compared

The script compares these 5 models:

1. **Random Forest** (Your primary model)
2. **Gradient Boosting** (Alternative ensemble method)
3. **Support Vector Machine (SVM)** (Kernel-based method)
4. **Neural Network (MLP)** (Deep learning approach)
5. **Logistic Regression** (Baseline linear method)

---

## 📋 Complete Command

```bash
# Navigate to project directory
cd /Users/battulamonika/force_detection_model

# Run the comparison
python3 model_comparison.py

# Save output to file (optional)
python3 model_comparison.py 2>&1 | tee model_comparison_results.txt
```

---

## 📊 What You'll See

### Output Format

```
====================================================================================================
  MODEL COMPARISON - MULTIPLE ALGORITHMS
====================================================================================================

Loading and preparing data...
✓ Loaded 2122 samples with 388 features
  Class distribution: 1269 Comfortable, 853 Uncomfortable
  Train: 1697 samples, Test: 425 samples

====================================================================================================
Training Random Forest...

Random Forest Results:
----------------------------------------------------------------------------------------------------
  Train Accuracy: 1.0000 (100.00%)
  Test Accuracy:  0.9835 (98.35%)
  Train F1-Score: 1.0000 (100.00%)
  Test F1-Score:  0.9835 (98.35%)
  Test ROC-AUC:   0.9981 (99.81%)
  CV F1-Score:    0.9669 ± 0.0147

[... Similar output for each model ...]

====================================================================================================
  COMPARISON TABLE - ALL MODELS
====================================================================================================

Model                          Train Acc    Test Acc     Test F1      Test ROC-AUC    CV F1          
----------------------------------------------------------------------------------------------------
Random Forest                  1.0000       0.9835       0.9835       0.9981          0.9669±0.0147
Gradient Boosting              1.0000       0.9812       0.9812       0.9981          0.9735±0.0125
Support Vector Machine (SVM)   0.9487       0.8682       0.8646       0.9387          0.8583±0.0204
Neural Network (MLP)           0.9888       0.8729       0.8716       0.9342          0.8414±0.0212
Logistic Regression            0.9334       0.8494       0.8491       0.9203          0.8367±0.0093

[... Detailed metrics, confusion matrices, etc. ...]
```

---

## 📁 Output Files

After running, you'll get:

1. **Console Output**: Real-time comparison results
2. **results/model_comparison.csv**: Comparison data in CSV format
3. **results/best_model_*.pkl**: Saved best model (if you want to use it)

### View CSV Results

```bash
# View the comparison CSV
cat results/model_comparison.csv

# Or open in spreadsheet
open results/model_comparison.csv
```

---

## 🔧 Customization Options

### Compare Only Specific Models

Edit `model_comparison.py` and modify the `models` list:

```python
# Example: Compare only 3 models
models = [
    (RandomForestClassifier(...), "Random Forest"),
    (GradientBoostingClassifier(...), "Gradient Boosting"),
    (SVC(...), "Support Vector Machine (SVM)")
]
```

### Change Model Parameters

Edit the model configurations in `model_comparison.py`:

```python
# Example: More trees in Random Forest
(RandomForestClassifier(
    n_estimators=200,  # Changed from 100
    max_depth=25,       # Changed from 20
    ...
), "Random Forest"),
```

---

## ⚠️ Troubleshooting

### Issue: "extracted_features.csv not found"

**Solution**: Run main.py first to extract features:
```bash
python3 main.py --model_type comfort_binary
```

### Issue: "Input X contains infinity"

**Solution**: Already fixed in the script - it handles infinity values automatically.

### Issue: "No valid labels found"

**Solution**: Ensure your features CSV has a `force_normal` column with valid values.

### Issue: Script takes too long

**Solution**: 
- Neural Network and SVM can be slow
- You can remove them from comparison if needed
- Or reduce dataset size for testing

---

## 📊 Understanding the Results

### Key Metrics to Look For

1. **Test Accuracy**: Overall correctness (higher is better)
2. **Test F1-Score**: Balance between precision and recall
3. **Test ROC-AUC**: Discrimination ability (closer to 1.0 is better)
4. **CV F1-Score**: Cross-validation stability (mean ± std)

### What Makes a Model "Best"

- **Highest Test Accuracy**: Best overall performance
- **High ROC-AUC**: Best discrimination ability
- **Low CV Std**: Most stable/consistent
- **Balanced Precision/Recall**: Good for both classes

---

## 🎯 Quick Reference

### Basic Run
```bash
python3 model_comparison.py
```

### Save Output
```bash
python3 model_comparison.py 2>&1 | tee comparison_output.txt
```

### View Results
```bash
# View CSV
cat results/model_comparison.csv

# View saved output
cat comparison_output.txt
```

---

## 📈 Expected Results

Based on your data, you should see:

- **Random Forest**: ~98% accuracy (BEST)
- **Gradient Boosting**: ~98% accuracy (very close)
- **SVM**: ~86-87% accuracy
- **Neural Network**: ~87% accuracy
- **Logistic Regression**: ~84-85% accuracy

---

## 💡 Tips

1. **Run after training**: Make sure features are extracted first
2. **Be patient**: Some models (SVM, Neural Network) take longer
3. **Check results**: Review the CSV file for detailed metrics
4. **Use in document**: Copy tables from output to your independent study document

---

## 🔄 Complete Workflow

```
1. Extract Features
   └──> python3 main.py --model_type comfort_binary

2. Run Comparison
   └──> python3 model_comparison.py

3. Review Results
   └──> Check console output and CSV file

4. Use in Document
   └──> Copy comparison tables to your document
```

---

**That's it! Run `python3 model_comparison.py` to compare all models!** 🚀

