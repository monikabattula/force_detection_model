"""
Comprehensive Metrics and Predictions Report
Shows complete train/test metrics, predictions, and analysis
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
import sys
sys.path.insert(0, str(Path(__file__).parent))

from src.model import ForceDetectionModel
from src.comfort_classifier import ComfortClassifier
from src.comfort_threshold import ComfortThresholdDeterminer

def print_section(title, char="="):
    """Print a formatted section header"""
    print("\n" + char * 100)
    print(f"  {title}")
    print(char * 100 + "\n")

def load_features():
    """Load extracted features"""
    features_path = Path("results/extracted_features.csv")
    if not features_path.exists():
        print("ERROR: extracted_features.csv not found. Run main.py first.")
        return None
    return pd.read_csv(features_path)

def evaluate_regression_model(features_df):
    """Evaluate regression model with detailed metrics"""
    print_section("REGRESSION MODEL - COMPLETE METRICS")
    
    # Load model
    model_path = Path("results/force_detection_model.pkl")
    if not model_path.exists():
        print("ERROR: force_detection_model.pkl not found. Train model first.")
        return
    
    model = ForceDetectionModel()
    model.load(str(model_path))
    
    # Prepare data
    valid_features = features_df[
        (features_df['force_normal'].notna()) & 
        (features_df['force_normal'] > 0)
    ].copy()
    
    if len(valid_features) == 0:
        print("ERROR: No valid labels found.")
        return
    
    X = valid_features[model.feature_names].fillna(0).values
    y = valid_features['force_normal'].values
    
    # Split (same as training)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale
    X_train_scaled = model.scaler.transform(X_train)
    X_test_scaled = model.scaler.transform(X_test)
    
    # Predictions
    y_train_pred = model.model.predict(X_train_scaled)
    y_test_pred = model.model.predict(X_test_scaled)
    
    # Calculate metrics
    train_mse = mean_squared_error(y_train, y_train_pred)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_rmse = np.sqrt(train_mse)
    train_r2 = r2_score(y_train, y_train_pred)
    
    test_mse = mean_squared_error(y_test, y_test_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_rmse = np.sqrt(test_mse)
    test_r2 = r2_score(y_test, y_test_pred)
    
    # Print metrics
    print("TRAIN SET METRICS:")
    print("-" * 100)
    print(f"  Number of samples: {len(y_train)}")
    print(f"  Mean Squared Error (MSE):     {train_mse:.6f}")
    print(f"  Root Mean Squared Error (RMSE): {train_rmse:.6f}")
    print(f"  Mean Absolute Error (MAE):   {train_mae:.6f}")
    print(f"  R² Score (Coefficient of Determination): {train_r2:.6f} ({train_r2*100:.2f}%)")
    print(f"  Mean Actual Force:           {np.mean(y_train):.6f}")
    print(f"  Mean Predicted Force:        {np.mean(y_train_pred):.6f}")
    print(f"  Std Actual Force:            {np.std(y_train):.6f}")
    print(f"  Std Predicted Force:         {np.std(y_train_pred):.6f}")
    
    print("\nTEST SET METRICS:")
    print("-" * 100)
    print(f"  Number of samples: {len(y_test)}")
    print(f"  Mean Squared Error (MSE):     {test_mse:.6f}")
    print(f"  Root Mean Squared Error (RMSE): {test_rmse:.6f}")
    print(f"  Mean Absolute Error (MAE):   {test_mae:.6f}")
    print(f"  R² Score (Coefficient of Determination): {test_r2:.6f} ({test_r2*100:.2f}%)")
    print(f"  Mean Actual Force:           {np.mean(y_test):.6f}")
    print(f"  Mean Predicted Force:        {np.mean(y_test_pred):.6f}")
    print(f"  Std Actual Force:            {np.std(y_test):.6f}")
    print(f"  Std Predicted Force:         {np.std(y_test_pred):.6f}")
    
    # Error analysis
    print("\nERROR ANALYSIS:")
    print("-" * 100)
    train_errors = np.abs(y_train - y_train_pred)
    test_errors = np.abs(y_test - y_test_pred)
    
    print(f"  Train - Mean Absolute Error: {np.mean(train_errors):.6f}")
    print(f"  Train - Median Absolute Error: {np.median(train_errors):.6f}")
    print(f"  Train - Max Absolute Error: {np.max(train_errors):.6f}")
    print(f"  Train - 95th Percentile Error: {np.percentile(train_errors, 95):.6f}")
    
    print(f"\n  Test - Mean Absolute Error: {np.mean(test_errors):.6f}")
    print(f"  Test - Median Absolute Error: {np.median(test_errors):.6f}")
    print(f"  Test - Max Absolute Error: {np.max(test_errors):.6f}")
    print(f"  Test - 95th Percentile Error: {np.percentile(test_errors, 95):.6f}")
    
    # Sample predictions
    print("\n" + "=" * 100)
    print("  SAMPLE PREDICTIONS (First 20 Test Samples)")
    print("=" * 100)
    print(f"\n{'Index':<8} {'Actual Force':<15} {'Predicted Force':<18} {'Error':<12} {'Error %':<12} {'Comfort Level':<15}")
    print("-" * 100)
    
    threshold_determiner = ComfortThresholdDeterminer()
    thresholds = threshold_determiner.determine_thresholds(
        valid_features, force_column='force_normal'
    )
    combined_threshold = thresholds['combined_threshold']
    
    for i in range(min(20, len(y_test))):
        actual = y_test[i]
        predicted = y_test_pred[i]
        error = abs(actual - predicted)
        error_pct = (error / (actual + 1e-10)) * 100
        
        if predicted <= combined_threshold * 0.60:
            comfort = "Comfortable"
        elif predicted <= combined_threshold * 0.85:
            comfort = "Moderate"
        else:
            comfort = "Uncomfortable"
        
        print(f"{i:<8} {actual:<15.6f} {predicted:<18.6f} {error:<12.6f} {error_pct:<12.2f}% {comfort:<15}")

def evaluate_binary_classifier(features_df):
    """Evaluate binary classifier with detailed metrics"""
    print_section("BINARY CLASSIFIER - COMPLETE METRICS")
    
    # Load model
    model_path = Path("results/comfort_classifier.pkl")
    if not model_path.exists():
        print("ERROR: comfort_classifier.pkl not found. Train model first.")
        return
    
    classifier = ComfortClassifier()
    classifier.load(str(model_path))
    
    # Prepare data
    valid_features = features_df[
        (features_df['force_normal'].notna()) & 
        (features_df['force_normal'] > 0)
    ].copy()
    
    if len(valid_features) == 0:
        print("ERROR: No valid labels found.")
        return
    
    # Create labels
    valid_features = classifier.create_labels_from_threshold(
        valid_features, force_column='force_normal'
    )
    
    X = valid_features[classifier.feature_names].fillna(0).values
    y = valid_features['comfort_label'].values
    
    # Split (same as training)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale
    X_train_scaled = classifier.scaler.transform(X_train)
    X_test_scaled = classifier.scaler.transform(X_test)
    
    # Predictions
    y_train_pred = classifier.model.predict(X_train_scaled)
    y_test_pred = classifier.model.predict(X_test_scaled)
    y_train_proba = classifier.model.predict_proba(X_train_scaled)
    y_test_proba = classifier.model.predict_proba(X_test_scaled)
    
    # Calculate metrics
    train_acc = accuracy_score(y_train, y_train_pred)
    train_precision = precision_score(y_train, y_train_pred, average='weighted')
    train_recall = recall_score(y_train, y_train_pred, average='weighted')
    train_f1 = f1_score(y_train, y_train_pred, average='weighted')
    train_roc_auc = roc_auc_score(y_train, y_train_proba[:, 1])
    
    test_acc = accuracy_score(y_test, y_test_pred)
    test_precision = precision_score(y_test, y_test_pred, average='weighted')
    test_recall = recall_score(y_test, y_test_pred, average='weighted')
    test_f1 = f1_score(y_test, y_test_pred, average='weighted')
    test_roc_auc = roc_auc_score(y_test, y_test_proba[:, 1])
    
    # Per-class metrics
    test_precision_0 = precision_score(y_test, y_test_pred, pos_label=0, zero_division=0)
    test_precision_1 = precision_score(y_test, y_test_pred, pos_label=1, zero_division=0)
    test_recall_0 = recall_score(y_test, y_test_pred, pos_label=0, zero_division=0)
    test_recall_1 = recall_score(y_test, y_test_pred, pos_label=1, zero_division=0)
    test_f1_0 = f1_score(y_test, y_test_pred, pos_label=0, zero_division=0)
    test_f1_1 = f1_score(y_test, y_test_pred, pos_label=1, zero_division=0)
    
    # Confusion matrices
    cm_train = confusion_matrix(y_train, y_train_pred)
    cm_test = confusion_matrix(y_test, y_test_pred)
    
    # Print metrics
    print("CLASS DISTRIBUTION:")
    print("-" * 100)
    print(f"  Total samples: {len(valid_features)}")
    print(f"  Comfortable (0): {np.sum(y == 0)} samples ({np.sum(y == 0)/len(y)*100:.2f}%)")
    print(f"  Uncomfortable (1): {np.sum(y == 1)} samples ({np.sum(y == 1)/len(y)*100:.2f}%)")
    print(f"  Comfort threshold: {classifier.comfort_threshold:.4f}")
    
    print("\nTRAIN SET METRICS:")
    print("-" * 100)
    print(f"  Number of samples: {len(y_train)}")
    print(f"  Accuracy:          {train_acc:.6f} ({train_acc*100:.2f}%)")
    print(f"  Precision (Weighted): {train_precision:.6f} ({train_precision*100:.2f}%)")
    print(f"  Recall (Weighted):    {train_recall:.6f} ({train_recall*100:.2f}%)")
    print(f"  F1-Score (Weighted):  {train_f1:.6f} ({train_f1*100:.2f}%)")
    print(f"  ROC-AUC:              {train_roc_auc:.6f} ({train_roc_auc*100:.2f}%)")
    
    print("\nTEST SET METRICS:")
    print("-" * 100)
    print(f"  Number of samples: {len(y_test)}")
    print(f"  Accuracy:          {test_acc:.6f} ({test_acc*100:.2f}%)")
    print(f"  Precision (Weighted): {test_precision:.6f} ({test_precision*100:.2f}%)")
    print(f"  Recall (Weighted):    {test_recall:.6f} ({test_recall*100:.2f}%)")
    print(f"  F1-Score (Weighted):  {test_f1:.6f} ({test_f1*100:.2f}%)")
    print(f"  ROC-AUC:              {test_roc_auc:.6f} ({test_roc_auc*100:.2f}%)")
    
    print("\nPER-CLASS METRICS (Test Set):")
    print("-" * 100)
    print(f"  Class 0 (Comfortable):")
    print(f"    Precision: {test_precision_0:.6f} ({test_precision_0*100:.2f}%)")
    print(f"    Recall:    {test_recall_0:.6f} ({test_recall_0*100:.2f}%)")
    print(f"    F1-Score:  {test_f1_0:.6f} ({test_f1_0*100:.2f}%)")
    print(f"  Class 1 (Uncomfortable):")
    print(f"    Precision: {test_precision_1:.6f} ({test_precision_1*100:.2f}%)")
    print(f"    Recall:    {test_recall_1:.6f} ({test_recall_1*100:.2f}%)")
    print(f"    F1-Score:  {test_f1_1:.6f} ({test_f1_1*100:.2f}%)")
    
    print("\nCONFUSION MATRIX (Train Set):")
    print("-" * 100)
    print("                Predicted")
    print(f"              Comfort (0)  Discomfort (1)")
    print(f"  Actual Comfort (0)    {cm_train[0][0]:6d}         {cm_train[0][1]:6d}")
    print(f"  Actual Discomfort (1) {cm_train[1][0]:6d}         {cm_train[1][1]:6d}")
    
    print("\nCONFUSION MATRIX (Test Set):")
    print("-" * 100)
    print("                Predicted")
    print(f"              Comfort (0)  Discomfort (1)")
    print(f"  Actual Comfort (0)    {cm_test[0][0]:6d}         {cm_test[0][1]:6d}")
    print(f"  Actual Discomfort (1) {cm_test[1][0]:6d}         {cm_test[1][1]:6d}")
    
    # Classification report
    print("\nCLASSIFICATION REPORT (Test Set):")
    print("-" * 100)
    print(classification_report(y_test, y_test_pred, 
                                target_names=['Comfortable', 'Uncomfortable']))
    
    # Sample predictions
    print("\n" + "=" * 100)
    print("  SAMPLE PREDICTIONS (First 20 Test Samples)")
    print("=" * 100)
    print(f"\n{'Index':<8} {'Actual':<10} {'Predicted':<12} {'Prob(0)':<12} {'Prob(1)':<12} {'Confidence':<12} {'Correct':<10}")
    print("-" * 100)
    
    for i in range(min(20, len(y_test))):
        actual = y_test[i]
        predicted = y_test_pred[i]
        prob_0 = y_test_proba[i][0]
        prob_1 = y_test_proba[i][1]
        confidence = max(prob_0, prob_1) * 100
        correct = "✓" if actual == predicted else "✗"
        
        actual_label = "Comfort" if actual == 0 else "Discomfort"
        pred_label = "Comfort" if predicted == 0 else "Discomfort"
        
        print(f"{i:<8} {actual_label:<10} {pred_label:<12} {prob_0:<12.4f} {prob_1:<12.4f} {confidence:<12.2f}% {correct:<10}")

def main():
    """Main function"""
    print_section("COMPREHENSIVE MODEL EVALUATION AND PREDICTIONS", "=")
    
    # Load features
    features_df = load_features()
    if features_df is None:
        return
    
    print(f"Loaded {len(features_df)} feature windows")
    print(f"Total features: {len([c for c in features_df.columns if c not in ['window_start', 'window_end', 'force_normal', 'dataset_id', 'file_path']])}")
    
    # Evaluate regression model
    evaluate_regression_model(features_df)
    
    # Evaluate binary classifier
    evaluate_binary_classifier(features_df)
    
    print_section("EVALUATION COMPLETE", "=")
    print("\nAll metrics and predictions have been displayed above.")
    print("Models are saved in results/ directory and ready to use.")

if __name__ == '__main__':
    main()

