"""
Model Comparison Script
Compares Random Forest with other machine learning models
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent))

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import joblib
from src.comfort_classifier import ComfortClassifier
from src.comfort_threshold import ComfortThresholdDeterminer

def print_section(title, char="="):
    """Print a formatted section header"""
    print("\n" + char * 100)
    print(f"  {title}")
    print(char * 100 + "\n")

def load_and_prepare_data():
    """Load features and prepare for model comparison"""
    features_path = Path("results/extracted_features.csv")
    if not features_path.exists():
        print("ERROR: extracted_features.csv not found. Run main.py first.")
        return None, None
    
    features_df = pd.read_csv(features_path)
    
    # Filter valid data
    valid_features = features_df[
        (features_df['force_normal'].notna()) & 
        (features_df['force_normal'] > 0)
    ].copy()
    
    if len(valid_features) == 0:
        print("ERROR: No valid labels found.")
        return None, None
    
    # Create binary labels using threshold
    threshold_determiner = ComfortThresholdDeterminer()
    thresholds = threshold_determiner.determine_thresholds(
        valid_features, force_column='force_normal'
    )
    combined_threshold = thresholds['combined_threshold']
    comfort_zone = combined_threshold * 0.85
    
    valid_features['comfort_label'] = (valid_features['force_normal'] > comfort_zone).astype(int)
    
    # Get feature names (exclude non-feature columns)
    exclude_cols = ['window_start', 'window_end', 'force_normal', 'dataset_id', 'file_path', 'comfort_label']
    feature_names = [col for col in valid_features.columns if col not in exclude_cols]
    
    X = valid_features[feature_names].fillna(0)
    
    # Replace infinity values with NaN, then fill with 0
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    
    # Convert to numpy array
    X = X.values
    y = valid_features['comfort_label'].values
    
    return X, y, feature_names, valid_features

def train_model(model, model_name, X_train, X_test, y_train, y_test, scaler):
    """Train a model and return metrics"""
    print(f"Training {model_name}...")
    
    # Scale features
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model.fit(X_train_scaled, y_train)
    
    # Predictions
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)
    
    # Probabilities (if available)
    try:
        y_train_proba = model.predict_proba(X_train_scaled)
        y_test_proba = model.predict_proba(X_test_scaled)
        has_proba = True
    except:
        has_proba = False
        y_train_proba = None
        y_test_proba = None
    
    # Calculate metrics
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    train_precision = precision_score(y_train, y_train_pred, average='weighted', zero_division=0)
    test_precision = precision_score(y_test, y_test_pred, average='weighted', zero_division=0)
    train_recall = recall_score(y_train, y_train_pred, average='weighted', zero_division=0)
    test_recall = recall_score(y_test, y_test_pred, average='weighted', zero_division=0)
    train_f1 = f1_score(y_train, y_train_pred, average='weighted', zero_division=0)
    test_f1 = f1_score(y_test, y_test_pred, average='weighted', zero_division=0)
    
    # Per-class metrics
    test_precision_0 = precision_score(y_test, y_test_pred, pos_label=0, zero_division=0)
    test_precision_1 = precision_score(y_test, y_test_pred, pos_label=1, zero_division=0)
    test_recall_0 = recall_score(y_test, y_test_pred, pos_label=0, zero_division=0)
    test_recall_1 = recall_score(y_test, y_test_pred, pos_label=1, zero_division=0)
    test_f1_0 = f1_score(y_test, y_test_pred, pos_label=0, zero_division=0)
    test_f1_1 = f1_score(y_test, y_test_pred, pos_label=1, zero_division=0)
    
    # ROC-AUC
    if has_proba:
        train_roc_auc = roc_auc_score(y_train, y_train_proba[:, 1])
        test_roc_auc = roc_auc_score(y_test, y_test_proba[:, 1])
    else:
        train_roc_auc = None
        test_roc_auc = None
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='f1_weighted')
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()
    
    # Confusion matrix
    cm_test = confusion_matrix(y_test, y_test_pred)
    
    metrics = {
        'model_name': model_name,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'train_precision': train_precision,
        'test_precision': test_precision,
        'train_recall': train_recall,
        'test_recall': test_recall,
        'train_f1': train_f1,
        'test_f1': test_f1,
        'train_roc_auc': train_roc_auc,
        'test_roc_auc': test_roc_auc,
        'cv_mean': cv_mean,
        'cv_std': cv_std,
        'test_precision_0': test_precision_0,
        'test_precision_1': test_precision_1,
        'test_recall_0': test_recall_0,
        'test_recall_1': test_recall_1,
        'test_f1_0': test_f1_0,
        'test_f1_1': test_f1_1,
        'confusion_matrix': cm_test,
        'model': model
    }
    
    return metrics

def compare_models():
    """Compare multiple models"""
    print_section("MODEL COMPARISON - MULTIPLE ALGORITHMS", "=")
    
    # Load and prepare data
    print("Loading and preparing data...")
    result = load_and_prepare_data()
    if result[0] is None:
        return
    
    X, y, feature_names, valid_features = result
    print(f"✓ Loaded {len(X)} samples with {len(feature_names)} features")
    print(f"  Class distribution: {np.sum(y == 0)} Comfortable, {np.sum(y == 1)} Uncomfortable")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train)} samples, Test: {len(X_test)} samples")
    
    # Initialize scaler
    scaler = StandardScaler()
    
    # Define models to compare
    models = [
        (RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        ), "Random Forest"),
        
        (GradientBoostingClassifier(
            n_estimators=100,
            max_depth=10,
            learning_rate=0.1,
            random_state=42,
            subsample=0.8
        ), "Gradient Boosting"),
        
        (SVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            probability=True,
            random_state=42,
            class_weight='balanced'
        ), "Support Vector Machine (SVM)"),
        
        (MLPClassifier(
            hidden_layer_sizes=(100, 50),
            activation='relu',
            solver='adam',
            alpha=0.0001,
            batch_size='auto',
            learning_rate='constant',
            learning_rate_init=0.001,
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1
        ), "Neural Network (MLP)"),
        
        (LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42,
            class_weight='balanced',
            solver='lbfgs'
        ), "Logistic Regression")
    ]
    
    # Train and evaluate all models
    all_metrics = []
    
    for model, model_name in models:
        print(f"\n{'='*100}")
        metrics = train_model(model, model_name, X_train, X_test, y_train, y_test, scaler)
        all_metrics.append(metrics)
        
        # Print results
        print(f"\n{model_name} Results:")
        print("-" * 100)
        print(f"  Train Accuracy: {metrics['train_accuracy']:.4f} ({metrics['train_accuracy']*100:.2f}%)")
        print(f"  Test Accuracy:  {metrics['test_accuracy']:.4f} ({metrics['test_accuracy']*100:.2f}%)")
        print(f"  Train F1-Score: {metrics['train_f1']:.4f} ({metrics['train_f1']*100:.2f}%)")
        print(f"  Test F1-Score:  {metrics['test_f1']:.4f} ({metrics['test_f1']*100:.2f}%)")
        if metrics['test_roc_auc'] is not None:
            print(f"  Test ROC-AUC:   {metrics['test_roc_auc']:.4f} ({metrics['test_roc_auc']*100:.2f}%)")
        print(f"  CV F1-Score:    {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
    
    # Create comparison table
    print_section("COMPARISON TABLE - ALL MODELS", "=")
    
    print(f"\n{'Model':<30} {'Train Acc':<12} {'Test Acc':<12} {'Test F1':<12} {'Test ROC-AUC':<15} {'CV F1':<15}")
    print("-" * 100)
    
    for metrics in all_metrics:
        roc_auc_str = f"{metrics['test_roc_auc']:.4f}" if metrics['test_roc_auc'] is not None else "N/A"
        print(f"{metrics['model_name']:<30} {metrics['train_accuracy']:<12.4f} {metrics['test_accuracy']:<12.4f} "
              f"{metrics['test_f1']:<12.4f} {roc_auc_str:<15} {metrics['cv_mean']:.4f}±{metrics['cv_std']:.4f}")
    
    # Detailed comparison
    print_section("DETAILED COMPARISON - TEST SET METRICS", "=")
    
    comparison_df = pd.DataFrame({
        'Model': [m['model_name'] for m in all_metrics],
        'Test Accuracy': [m['test_accuracy'] for m in all_metrics],
        'Test Precision': [m['test_precision'] for m in all_metrics],
        'Test Recall': [m['test_recall'] for m in all_metrics],
        'Test F1-Score': [m['test_f1'] for m in all_metrics],
        'Test ROC-AUC': [m['test_roc_auc'] if m['test_roc_auc'] is not None else np.nan for m in all_metrics],
        'CV F1 Mean': [m['cv_mean'] for m in all_metrics],
        'CV F1 Std': [m['cv_std'] for m in all_metrics]
    })
    
    print(comparison_df.to_string(index=False))
    
    # Per-class comparison
    print_section("PER-CLASS METRICS COMPARISON (Test Set)", "=")
    
    print(f"\n{'Model':<30} {'Precision (0)':<15} {'Recall (0)':<15} {'F1 (0)':<12} {'Precision (1)':<15} {'Recall (1)':<15} {'F1 (1)':<12}")
    print("-" * 120)
    
    for metrics in all_metrics:
        print(f"{metrics['model_name']:<30} {metrics['test_precision_0']:<15.4f} {metrics['test_recall_0']:<15.4f} "
              f"{metrics['test_f1_0']:<12.4f} {metrics['test_precision_1']:<15.4f} {metrics['test_recall_1']:<15.4f} "
              f"{metrics['test_f1_1']:<12.4f}")
    
    # Confusion matrices
    print_section("CONFUSION MATRICES (Test Set)", "=")
    
    for metrics in all_metrics:
        cm = metrics['confusion_matrix']
        print(f"\n{metrics['model_name']}:")
        print("                Predicted")
        print(f"              Comfort (0)  Discomfort (1)")
        print(f"  Actual Comfort (0)    {cm[0][0]:6d}         {cm[0][1]:6d}")
        print(f"  Actual Discomfort (1) {cm[1][0]:6d}         {cm[1][1]:6d}")
    
    # Find best model
    print_section("BEST MODEL ANALYSIS", "=")
    
    best_acc_idx = np.argmax([m['test_accuracy'] for m in all_metrics])
    best_f1_idx = np.argmax([m['test_f1'] for m in all_metrics])
    best_roc_idx = np.argmax([m['test_roc_auc'] if m['test_roc_auc'] is not None else 0 for m in all_metrics])
    
    print(f"Best Test Accuracy: {all_metrics[best_acc_idx]['model_name']} ({all_metrics[best_acc_idx]['test_accuracy']*100:.2f}%)")
    print(f"Best Test F1-Score: {all_metrics[best_f1_idx]['model_name']} ({all_metrics[best_f1_idx]['test_f1']*100:.2f}%)")
    print(f"Best Test ROC-AUC:  {all_metrics[best_roc_idx]['model_name']} ({all_metrics[best_roc_idx]['test_roc_auc']*100:.2f}%)")
    
    # Save comparison results
    comparison_df.to_csv('results/model_comparison.csv', index=False)
    print(f"\n✓ Comparison results saved to results/model_comparison.csv")
    
    # Save best model
    best_model = all_metrics[best_acc_idx]
    joblib.dump(best_model['model'], f"results/best_model_{best_model['model_name'].lower().replace(' ', '_')}.pkl")
    print(f"✓ Best model ({best_model['model_name']}) saved to results/")
    
    return all_metrics, comparison_df

def main():
    """Main function"""
    try:
        all_metrics, comparison_df = compare_models()
        
        print_section("COMPARISON COMPLETE", "=")
        print("\nSummary:")
        print(f"  ✓ Compared {len(all_metrics)} models")
        print(f"  ✓ Results saved to results/model_comparison.csv")
        print(f"  ✓ Best model saved")
        print("\nUse these results in your independent study document!")
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()

