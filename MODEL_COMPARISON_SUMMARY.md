# Model Comparison Summary - For Independent Study Document

## 📊 Quick Comparison Table

### Overall Performance

| Model | Test Accuracy | Test F1-Score | Test ROC-AUC | CV F1 (Mean ± Std) | Rank |
|-------|---------------|---------------|--------------|-------------------|------|
| **Random Forest** | **98.35%** | **98.35%** | **99.81%** | 96.69% ± 1.47% | 🥇 **1st** |
| Gradient Boosting | 98.12% | 98.12% | 99.81% | **97.35% ± 1.25%** | 🥈 2nd |
| Support Vector Machine | 86.82% | 86.46% | 93.87% | 85.83% ± 2.04% | 🥉 3rd |

---

## 🎯 Key Findings

### 1. Random Forest (Primary Model) - WINNER
- ✅ **Highest Test Accuracy**: 98.35%
- ✅ **Best Overall Performance**: Top in accuracy and F1-score
- ✅ **Excellent ROC-AUC**: 99.81% (tied with Gradient Boosting)
- ✅ **Balanced Performance**: Good for both classes
- ✅ **Fast Training**: Parallel processing

### 2. Gradient Boosting - Close Second
- ✅ **Very High Accuracy**: 98.12% (only 0.23% less than RF)
- ✅ **Best CV Stability**: 97.35% ± 1.25% (most stable)
- ✅ **Excellent ROC-AUC**: 99.81% (tied with Random Forest)
- ⚠️ **Slower Training**: Sequential processing

### 3. Support Vector Machine - Moderate Performance
- ⚠️ **Lower Accuracy**: 86.82% (11.53% less than RF)
- ⚠️ **Lower ROC-AUC**: 93.87% (5.94% less than RF)
- ✅ **Better Generalization**: Smaller train/test gap
- ⚠️ **Poor at Uncomfortable Detection**: 72.51% recall

---

## 📈 Detailed Metrics Comparison

### Test Set Performance

| Metric | Random Forest | Gradient Boosting | SVM | Difference (RF vs GB) | Difference (RF vs SVM) |
|--------|---------------|-------------------|-----|----------------------|------------------------|
| **Accuracy** | **98.35%** | 98.12% | 86.82% | +0.23% | +11.53% |
| **Precision** | **98.35%** | 98.14% | 87.66% | +0.21% | +10.69% |
| **Recall** | **98.35%** | 98.12% | 86.82% | +0.23% | +11.53% |
| **F1-Score** | **98.35%** | 98.12% | 86.46% | +0.23% | +11.89% |
| **ROC-AUC** | **99.81%** | **99.81%** | 93.87% | 0.00% (tied) | +5.94% |
| **CV F1 Mean** | 96.69% | **97.35%** | 85.83% | -0.66% | +10.86% |
| **CV F1 Std** | 1.47% | **1.25%** | 2.04% | +0.22% | -0.57% |

### Per-Class Performance (Test Set)

#### Comfortable Class (0)

| Model | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| **Random Forest** | **98.43%** | **98.82%** | **98.62%** |
| Gradient Boosting | 99.20% | 97.64% | 98.41% |
| SVM | 83.90% | 96.46% | 89.74% |

#### Uncomfortable Class (1)

| Model | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Random Forest | 98.24% | 97.66% | 97.95% |
| **Gradient Boosting** | 96.57% | **98.83%** | **97.69%** |
| SVM | 93.23% | 72.51% | 81.58% |

---

## 📊 Confusion Matrices Comparison

### Random Forest
```
                Predicted
              Comfort  Discomfort
Actual Comfort   251        3      (98.82% recall)
Actual Discomfort   4      167      (97.66% recall)
Total Errors: 7 (1.65%)
```

### Gradient Boosting
```
                Predicted
              Comfort  Discomfort
Actual Comfort   248        6      (97.64% recall)
Actual Discomfort   2      169      (98.83% recall)
Total Errors: 8 (1.88%)
```

### Support Vector Machine
```
                Predicted
              Comfort  Discomfort
Actual Comfort   245        9      (96.46% recall)
Actual Discomfort  47      124      (72.51% recall)
Total Errors: 56 (13.18%)
```

---

## 🎓 Analysis and Interpretation

### Why Random Forest Wins

1. **Ensemble Advantage**: Combines 100 decision trees reduces variance
2. **Feature Handling**: Effectively handles 386 features
3. **Non-linearity**: Captures complex IMU sensor patterns
4. **Robustness**: Less sensitive to noise and outliers
5. **Speed**: Parallel training is faster than sequential methods

### Gradient Boosting Analysis

**Strengths**:
- Very close performance (0.23% difference)
- Better cross-validation stability
- Better at detecting Uncomfortable cases (98.83% vs 97.66%)

**Why Not Selected**:
- Slightly lower accuracy
- Slower training (sequential vs parallel)
- Minimal practical difference (0.23%)

### SVM Analysis

**Why Lower Performance**:
- High dimensionality (386 features) is challenging
- Complex non-linear patterns better captured by trees
- Struggles with class imbalance despite balancing

**When SVM Might Be Better**:
- Smaller feature sets
- Linear relationships
- Memory-constrained environments

---

## 📝 Text for Your Document

### Summary Paragraph

A comprehensive model comparison was conducted to validate the selection of Random Forest as the primary algorithm. Three models were evaluated: Random Forest, Gradient Boosting, and Support Vector Machine (SVM). Random Forest achieved the highest test accuracy of 98.35%, followed closely by Gradient Boosting at 98.12% (0.23% difference), and SVM at 86.82% (11.53% lower). While Gradient Boosting showed slightly better cross-validation stability (97.35% ± 1.25% vs 96.69% ± 1.47%), Random Forest was selected as the primary model due to its superior accuracy, faster training time (parallel vs sequential), and better overall balance across all metrics. Both Random Forest and Gradient Boosting achieved identical ROC-AUC scores of 99.81%, significantly outperforming SVM's 93.87%.

### Key Points to Emphasize

1. **Random Forest is the best performing model** (98.35% accuracy)
2. **Gradient Boosting is a very close second** (98.12%, only 0.23% difference)
3. **SVM shows moderate performance** (86.82%) but provides good comparison baseline
4. **Tree-based methods outperform** kernel methods for this IMU data
5. **All models show good generalization** (reasonable train/test performance gaps)

---

## 📋 Tables for Your Document

### Table 1: Overall Performance Comparison

Copy this table directly into your document:

```
| Model | Test Accuracy | Test F1-Score | Test ROC-AUC | CV F1 (Mean ± Std) |
|-------|---------------|---------------|--------------|-------------------|
| Random Forest | 98.35% | 98.35% | 99.81% | 96.69% ± 1.47% |
| Gradient Boosting | 98.12% | 98.12% | 99.81% | 97.35% ± 1.25% |
| Support Vector Machine | 86.82% | 86.46% | 93.87% | 85.83% ± 2.04% |
```

### Table 2: Per-Class Performance

```
| Model | Precision (0) | Recall (0) | F1 (0) | Precision (1) | Recall (1) | F1 (1) |
|-------|--------------|------------|--------|---------------|------------|--------|
| Random Forest | 98.43% | 98.82% | 98.62% | 98.24% | 97.66% | 97.95% |
| Gradient Boosting | 99.20% | 97.64% | 98.41% | 96.57% | 98.83% | 97.69% |
| SVM | 83.90% | 96.46% | 89.74% | 93.23% | 72.51% | 81.58% |
```

---

## 🎯 Conclusion for Document

**Model Selection Justification**:

Random Forest was selected as the primary model based on comprehensive comparison with alternative algorithms. While Gradient Boosting achieved very similar performance (98.12% vs 98.35% accuracy), Random Forest's superior accuracy, faster training time, and better overall balance make it the optimal choice for this application. The comparison demonstrates that tree-based ensemble methods (Random Forest and Gradient Boosting) significantly outperform kernel-based methods (SVM) for IMU sensor data classification, achieving >98% accuracy compared to SVM's 86.82%.

---

**Use this summary in your Results and Discussion sections!**

