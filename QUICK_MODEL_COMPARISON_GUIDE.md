# Quick Guide: Running Model Comparison

## 🎯 Simple 2-Step Process

### Step 1: Make Sure Features Are Extracted
```bash
cd /Users/battulamonika/force_detection_model
python3 main.py --model_type comfort_binary
```
⏱️ Takes ~30 seconds

### Step 2: Run Model Comparison
```bash
python3 model_comparison.py
```
⏱️ Takes ~2-5 minutes (trains 5 models)

---

## 📊 What Gets Compared

The script automatically compares these 5 models:

1. ✅ **Random Forest** (Your model)
2. ✅ **Gradient Boosting** 
3. ✅ **Support Vector Machine (SVM)**
4. ✅ **Neural Network (MLP)**
5. ✅ **Logistic Regression**

---

## 📋 Complete Command (Copy & Paste)

```bash
cd /Users/battulamonika/force_detection_model && python3 model_comparison.py
```

---

## 📁 What You Get

### Console Output
Shows real-time results for each model:
- Training metrics
- Test metrics
- Comparison table
- Best model analysis

### Saved Files
- `results/model_comparison.csv` - All metrics in CSV format
- `results/best_model_*.pkl` - Best performing model saved

---

## 📊 Expected Results

You'll see a comparison table like this:

```
Model                          Test Acc     Test F1      Test ROC-AUC
----------------------------------------------------------------------
Random Forest                  98.35%       98.35%        99.81%  ⭐ BEST
Gradient Boosting              98.12%       98.12%        99.81%
Support Vector Machine (SVM)   86.82%       86.46%        93.87%
Neural Network (MLP)           87.29%       87.16%        93.42%
Logistic Regression            84.94%       84.91%        92.03%
```

---

## 💡 Quick Tips

1. **First Time?** Run `main.py` first to extract features
2. **Save Output?** Add `2>&1 | tee comparison.txt` to save results
3. **View CSV?** Open `results/model_comparison.csv` in Excel/Numbers
4. **Use Results?** Copy tables from output to your document

---

## 🔍 View Results

### View CSV File
```bash
cat results/model_comparison.csv
```

### View Saved Output
```bash
cat model_comparison_results.txt
```

---

## ✅ That's It!

Just run:
```bash
python3 model_comparison.py
```

And you'll get a complete comparison of all models with accuracy, F1-score, ROC-AUC, and more! 🚀

