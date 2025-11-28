# Model Comparison Section for Independent Study Document

## Comparative Analysis of Machine Learning Models

This section compares the performance of the Random Forest model (primary model) with two alternative machine learning algorithms: **Gradient Boosting** and **Support Vector Machine (SVM)**.

---

## Comparison Results Summary

### Overall Performance Comparison

| Model | Test Accuracy | Test F1-Score | Test ROC-AUC | CV F1-Score (Mean ± Std) |
|-------|---------------|---------------|--------------|--------------------------|
| **Random Forest** | **98.35%** | **98.35%** | **99.81%** | **96.69% ± 1.47%** |
| Gradient Boosting | 98.12% | 98.12% | 99.81% | 97.35% ± 1.25% |
| Support Vector Machine (SVM) | 86.82% | 86.46% | 93.87% | 85.83% ± 2.04% |
| Neural Network (MLP) | 87.29% | 87.16% | 93.42% | 84.14% ± 2.12% |
| Logistic Regression | 84.94% | 84.91% | 92.03% | 83.67% ± 0.93% |

### Key Findings

1. **Random Forest achieves the highest test accuracy** (98.35%)
2. **Gradient Boosting performs very similarly** (98.12%) with slightly better cross-validation stability
3. **SVM shows moderate performance** (86.82%) but with lower computational complexity
4. **Neural Network and Logistic Regression** show lower performance on this dataset

---

## Detailed Model Comparison

### 1. Random Forest (Primary Model)

**Configuration**:
- Algorithm: Random Forest Classifier
- Number of Trees: 100
- Max Depth: 20
- Class Weight: Balanced

**Performance Metrics**:
- **Train Accuracy**: 100.00%
- **Test Accuracy**: 98.35%
- **Test Precision**: 98.35%
- **Test Recall**: 98.35%
- **Test F1-Score**: 98.35%
- **Test ROC-AUC**: 99.81%
- **Cross-Validation F1**: 96.69% ± 1.47%

**Per-Class Performance**:
- Comfortable (0): Precision 98.43%, Recall 98.82%, F1 98.62%
- Uncomfortable (1): Precision 98.24%, Recall 97.66%, F1 97.95%

**Confusion Matrix (Test Set)**:
```
                Predicted
              Comfort (0)  Discomfort (1)
Actual Comfort (0)       251              3
Actual Discomfort (1)      4            167
```

**Strengths**:
- Highest overall accuracy
- Excellent balance between precision and recall
- Robust to overfitting (good train/test gap)
- Provides feature importance
- Fast training and prediction

**Weaknesses**:
- Slightly lower cross-validation stability than Gradient Boosting
- Less interpretable than linear models

---

### 2. Gradient Boosting (Alternative Model 1)

**Configuration**:
- Algorithm: Gradient Boosting Classifier
- Number of Estimators: 100
- Max Depth: 10
- Learning Rate: 0.1
- Subsample: 0.8

**Performance Metrics**:
- **Train Accuracy**: 100.00%
- **Test Accuracy**: 98.12%
- **Test Precision**: 98.14%
- **Test Recall**: 98.12%
- **Test F1-Score**: 98.12%
- **Test ROC-AUC**: 99.81%
- **Cross-Validation F1**: 97.35% ± 1.25%

**Per-Class Performance**:
- Comfortable (0): Precision 99.20%, Recall 97.64%, F1 98.41%
- Uncomfortable (1): Precision 96.57%, Recall 98.83%, F1 97.69%

**Confusion Matrix (Test Set)**:
```
                Predicted
              Comfort (0)  Discomfort (1)
Actual Comfort (0)       248              6
Actual Discomfort (1)      2            169
```

**Strengths**:
- Excellent performance (98.12% accuracy)
- Best cross-validation stability (97.35% ± 1.25%)
- Better at detecting Uncomfortable cases (98.83% recall)
- Sequential learning can capture complex patterns

**Weaknesses**:
- Slightly lower overall accuracy than Random Forest
- Longer training time (sequential)
- More sensitive to hyperparameters

**Comparison with Random Forest**:
- **Accuracy Difference**: -0.23% (Random Forest is better)
- **CV Stability**: +0.66% (Gradient Boosting is more stable)
- **ROC-AUC**: Identical (99.81%)
- **Training Time**: Gradient Boosting is slower

---

### 3. Support Vector Machine - SVM (Alternative Model 2)

**Configuration**:
- Algorithm: Support Vector Classifier
- Kernel: RBF (Radial Basis Function)
- C: 1.0
- Gamma: 'scale'
- Class Weight: Balanced

**Performance Metrics**:
- **Train Accuracy**: 94.87%
- **Test Accuracy**: 86.82%
- **Test Precision**: 87.66%
- **Test Recall**: 86.82%
- **Test F1-Score**: 86.46%
- **Test ROC-AUC**: 93.87%
- **Cross-Validation F1**: 85.83% ± 2.04%

**Per-Class Performance**:
- Comfortable (0): Precision 83.90%, Recall 96.46%, F1 89.74%
- Uncomfortable (1): Precision 93.23%, Recall 72.51%, F1 81.58%

**Confusion Matrix (Test Set)**:
```
                Predicted
              Comfort (0)  Discomfort (1)
Actual Comfort (0)       245              9
Actual Discomfort (1)     47            124
```

**Strengths**:
- Good generalization (smaller train/test gap)
- Effective for high-dimensional data
- Memory efficient (uses support vectors only)
- Good at detecting Comfortable cases (96.46% recall)

**Weaknesses**:
- Lower overall accuracy (86.82%)
- Poor at detecting Uncomfortable cases (72.51% recall)
- Slower prediction for large datasets
- Requires feature scaling

**Comparison with Random Forest**:
- **Accuracy Difference**: -11.53% (Random Forest is significantly better)
- **ROC-AUC Difference**: -5.94% (Random Forest is better)
- **Training Time**: SVM is slower for large datasets
- **Interpretability**: SVM is less interpretable

---

## Statistical Analysis

### Performance Ranking

1. **Random Forest**: 98.35% accuracy ⭐ **BEST**
2. **Gradient Boosting**: 98.12% accuracy (0.23% difference)
3. **Neural Network**: 87.29% accuracy
4. **SVM**: 86.82% accuracy
5. **Logistic Regression**: 84.94% accuracy

### Cross-Validation Stability

1. **Gradient Boosting**: 97.35% ± 1.25% (most stable)
2. **Random Forest**: 96.69% ± 1.47%
3. **Logistic Regression**: 83.67% ± 0.93% (lowest variance)
4. **SVM**: 85.83% ± 2.04%
5. **Neural Network**: 84.14% ± 2.12% (highest variance)

### ROC-AUC Comparison

1. **Random Forest & Gradient Boosting**: 99.81% (tied)
2. **SVM**: 93.87%
3. **Neural Network**: 93.42%
4. **Logistic Regression**: 92.03%

---

## Discussion

### Why Random Forest Performs Best

1. **Ensemble Method**: Combines multiple decision trees reduces variance
2. **Feature Importance**: Can identify most relevant features
3. **Handles Non-linearity**: Captures complex relationships in IMU data
4. **Robust to Outliers**: Less sensitive to noise in sensor data
5. **Balanced Performance**: Good precision and recall for both classes

### Gradient Boosting vs Random Forest

**Similarities**:
- Both are ensemble methods
- Both achieve >98% accuracy
- Both have excellent ROC-AUC (99.81%)

**Differences**:
- Random Forest: Parallel training, slightly better accuracy
- Gradient Boosting: Sequential training, better CV stability
- Gradient Boosting: Better at detecting Uncomfortable cases
- Random Forest: Faster training and prediction

**Recommendation**: Random Forest is preferred for this application due to:
- Higher accuracy (98.35% vs 98.12%)
- Faster training and prediction
- Better overall balance

### SVM Performance Analysis

**Why SVM Performs Lower**:
1. **High Dimensionality**: 386 features may be challenging for SVM
2. **Non-linear Patterns**: IMU data has complex patterns better captured by tree-based methods
3. **Class Imbalance**: Even with class_weight='balanced', SVM struggles more than ensemble methods

**When SVM Might Be Preferred**:
- Smaller datasets
- Need for interpretable decision boundaries
- Memory constraints
- Linear relationships (though RBF kernel helps)

---

## Conclusion

### Model Selection Rationale

**Random Forest is selected as the primary model** because:

1. **Highest Accuracy**: 98.35% test accuracy
2. **Excellent ROC-AUC**: 99.81% (tied with Gradient Boosting)
3. **Balanced Performance**: Good precision and recall for both classes
4. **Practical Advantages**: Fast training, feature importance, robust
5. **Proven Performance**: Consistent across train/test/validation sets

### Alternative Models Considered

- **Gradient Boosting**: Excellent alternative (98.12%), better CV stability, but slower
- **SVM**: Moderate performance (86.82%), good for comparison but not optimal for this task

### Final Recommendation

For production deployment, **Random Forest** is recommended due to its superior accuracy, speed, and robustness. Gradient Boosting serves as an excellent backup option if slightly better generalization is needed, though the 0.23% accuracy difference is minimal.

---

## Tables for Document

### Table 1: Overall Performance Comparison

| Model | Train Accuracy | Test Accuracy | Test F1-Score | Test ROC-AUC | CV F1 (Mean ± Std) |
|-------|----------------|---------------|---------------|--------------|-------------------|
| Random Forest | 100.00% | **98.35%** | **98.35%** | **99.81%** | 96.69% ± 1.47% |
| Gradient Boosting | 100.00% | 98.12% | 98.12% | 99.81% | **97.35% ± 1.25%** |
| SVM | 94.87% | 86.82% | 86.46% | 93.87% | 85.83% ± 2.04% |

### Table 2: Per-Class Performance (Test Set)

| Model | Precision (0) | Recall (0) | F1 (0) | Precision (1) | Recall (1) | F1 (1) |
|-------|--------------|------------|--------|---------------|------------|--------|
| Random Forest | 98.43% | 98.82% | 98.62% | 98.24% | 97.66% | 97.95% |
| Gradient Boosting | 99.20% | 97.64% | 98.41% | 96.57% | 98.83% | 97.69% |
| SVM | 83.90% | 96.46% | 89.74% | 93.23% | 72.51% | 81.58% |

### Table 3: Confusion Matrices (Test Set)

**Random Forest**:
```
                Predicted
              Comfort  Discomfort
Actual Comfort   251        3
Actual Discomfort   4      167
```

**Gradient Boosting**:
```
                Predicted
              Comfort  Discomfort
Actual Comfort   248        6
Actual Discomfort   2      169
```

**SVM**:
```
                Predicted
              Comfort  Discomfort
Actual Comfort   245        9
Actual Discomfort  47      124
```

---

## Key Takeaways for Document

1. **Random Forest is the best performing model** (98.35% accuracy)
2. **Gradient Boosting is a close second** (98.12% accuracy, better CV stability)
3. **SVM shows moderate performance** (86.82% accuracy) but provides good comparison baseline
4. **All models show good generalization** (reasonable train/test gaps)
5. **Tree-based methods (RF, GB) outperform** linear/kernel methods (SVM, LR) for this IMU data

---

**Use this section in your Results and Discussion sections of the independent study document!**

