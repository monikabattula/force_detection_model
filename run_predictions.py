"""
Run Predictions Using Trained Models
This script loads the trained models and makes predictions on data
"""

import pandas as pd
import numpy as np
from pathlib import Path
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

def load_features_for_prediction():
    """Load features from extracted_features.csv for prediction"""
    features_path = Path("results/extracted_features.csv")
    if not features_path.exists():
        print("ERROR: extracted_features.csv not found.")
        print("Please run main.py first to extract features.")
        return None
    return pd.read_csv(features_path)

def run_regression_predictions(features_df):
    """Run predictions using regression model"""
    print_section("REGRESSION MODEL - FORCE PREDICTIONS")
    
    # Load model
    model_path = Path("results/force_detection_model.pkl")
    if not model_path.exists():
        print("ERROR: force_detection_model.pkl not found.")
        print("Please train the regression model first: python main.py --model_type regression")
        return
    
    print("Loading regression model...")
    model = ForceDetectionModel()
    model.load(str(model_path))
    print(f"✓ Model loaded successfully")
    print(f"  Model type: {model.model_type}")
    print(f"  Number of features: {len(model.feature_names)}")
    
    # Prepare data (use all samples, even if they don't have labels)
    prediction_data = features_df[model.feature_names].fillna(0)
    
    print(f"\nMaking predictions on {len(prediction_data)} samples...")
    
    # Make predictions
    predictions = model.predict(prediction_data)
    
    print(f"✓ Predictions completed")
    print(f"  Predicted {len(predictions)} force values")
    
    # Statistics
    print("\nPREDICTION STATISTICS:")
    print("-" * 100)
    print(f"  Mean predicted force: {np.mean(predictions):.6f}")
    print(f"  Median predicted force: {np.median(predictions):.6f}")
    print(f"  Std predicted force: {np.std(predictions):.6f}")
    print(f"  Min predicted force: {np.min(predictions):.6f}")
    print(f"  Max predicted force: {np.max(predictions):.6f}")
    
    # Determine comfort levels
    threshold_determiner = ComfortThresholdDeterminer()
    if 'force_normal' in features_df.columns:
        valid_features = features_df[
            (features_df['force_normal'].notna()) & 
            (features_df['force_normal'] > 0)
        ]
        if len(valid_features) > 0:
            thresholds = threshold_determiner.determine_thresholds(
                valid_features, force_column='force_normal'
            )
            combined_threshold = thresholds['combined_threshold']
        else:
            combined_threshold = 3.6310  # Default threshold
    else:
        combined_threshold = 3.6310  # Default threshold
    
    comfortable_zone = combined_threshold * 0.60
    moderate_zone = combined_threshold * 0.85
    
    # Classify predictions
    comfortable_count = np.sum(predictions <= comfortable_zone)
    moderate_count = np.sum((predictions > comfortable_zone) & (predictions <= moderate_zone))
    uncomfortable_count = np.sum(predictions > moderate_zone)
    
    print("\nCOMFORT LEVEL DISTRIBUTION:")
    print("-" * 100)
    print(f"  Comfortable (≤ {comfortable_zone:.4f}): {comfortable_count} samples ({comfortable_count/len(predictions)*100:.2f}%)")
    print(f"  Moderate ({comfortable_zone:.4f} < Force ≤ {moderate_zone:.4f}): {moderate_count} samples ({moderate_count/len(predictions)*100:.2f}%)")
    print(f"  Uncomfortable (> {moderate_zone:.4f}): {uncomfortable_count} samples ({uncomfortable_count/len(predictions)*100:.2f}%)")
    
    # Show sample predictions
    print("\n" + "=" * 100)
    print("  SAMPLE PREDICTIONS (First 30 samples)")
    print("=" * 100)
    print(f"\n{'Index':<8} {'Predicted Force':<18} {'Comfort Level':<15}")
    print("-" * 100)
    
    for i in range(min(30, len(predictions))):
        pred = predictions[i]
        if pred <= comfortable_zone:
            comfort = "Comfortable"
        elif pred <= moderate_zone:
            comfort = "Moderate"
        else:
            comfort = "Uncomfortable"
        print(f"{i:<8} {pred:<18.6f} {comfort:<15}")
    
    # Compare with actual if available
    if 'force_normal' in features_df.columns:
        valid_mask = (features_df['force_normal'].notna()) & (features_df['force_normal'] > 0)
        if valid_mask.sum() > 0:
            actual_forces = features_df.loc[valid_mask, 'force_normal'].values
            predicted_forces = predictions[valid_mask]
            
            print("\n" + "=" * 100)
            print("  PREDICTION vs ACTUAL (Samples with labels)")
            print("=" * 100)
            print(f"\n{'Index':<8} {'Actual Force':<15} {'Predicted Force':<18} {'Error':<12} {'Comfort Level':<15}")
            print("-" * 100)
            
            for i in range(min(20, len(actual_forces))):
                actual = actual_forces[i]
                predicted = predicted_forces[i]
                error = abs(actual - predicted)
                
                if predicted <= comfortable_zone:
                    comfort = "Comfortable"
                elif predicted <= moderate_zone:
                    comfort = "Moderate"
                else:
                    comfort = "Uncomfortable"
                
                print(f"{i:<8} {actual:<15.6f} {predicted:<18.6f} {error:<12.6f} {comfort:<15}")
    
    return predictions

def run_binary_predictions(features_df):
    """Run predictions using binary classifier"""
    print_section("BINARY CLASSIFIER - COMFORT PREDICTIONS")
    
    # Load model
    model_path = Path("results/comfort_classifier.pkl")
    if not model_path.exists():
        print("ERROR: comfort_classifier.pkl not found.")
        print("Please train the binary classifier first: python main.py --model_type comfort_binary")
        return
    
    print("Loading binary classifier...")
    classifier = ComfortClassifier()
    classifier.load(str(model_path))
    print(f"✓ Model loaded successfully")
    print(f"  Comfort threshold: {classifier.comfort_threshold:.4f}")
    print(f"  Number of features: {len(classifier.feature_names)}")
    
    # Prepare data
    prediction_data = features_df[classifier.feature_names].fillna(0)
    
    print(f"\nMaking predictions on {len(prediction_data)} samples...")
    
    # Make predictions
    predictions = classifier.predict(prediction_data)
    probabilities = classifier.predict_proba(prediction_data)
    
    print(f"✓ Predictions completed")
    print(f"  Predicted {len(predictions)} comfort levels")
    
    # Statistics
    comfortable_count = np.sum(predictions == 0)
    uncomfortable_count = np.sum(predictions == 1)
    
    print("\nPREDICTION STATISTICS:")
    print("-" * 100)
    print(f"  Comfortable (0): {comfortable_count} samples ({comfortable_count/len(predictions)*100:.2f}%)")
    print(f"  Uncomfortable (1): {uncomfortable_count} samples ({uncomfortable_count/len(predictions)*100:.2f}%)")
    print(f"  Mean confidence (Comfortable): {np.mean(probabilities[:, 0])*100:.2f}%")
    print(f"  Mean confidence (Uncomfortable): {np.mean(probabilities[:, 1])*100:.2f}%")
    
    # Show sample predictions
    print("\n" + "=" * 100)
    print("  SAMPLE PREDICTIONS (First 30 samples)")
    print("=" * 100)
    print(f"\n{'Index':<8} {'Predicted':<12} {'Prob(Comfort)':<15} {'Prob(Discomfort)':<18} {'Confidence':<12} {'Comfort Level':<15}")
    print("-" * 100)
    
    for i in range(min(30, len(predictions))):
        pred = predictions[i]
        prob_comfort = probabilities[i][0]
        prob_discomfort = probabilities[i][1]
        confidence = max(prob_comfort, prob_discomfort) * 100
        
        pred_label = "Comfortable" if pred == 0 else "Uncomfortable"
        
        print(f"{i:<8} {pred_label:<12} {prob_comfort:<15.4f} {prob_discomfort:<18.4f} {confidence:<12.2f}% {pred_label:<15}")
    
    # Compare with actual if available
    if 'force_normal' in features_df.columns:
        valid_features = features_df[
            (features_df['force_normal'].notna()) & 
            (features_df['force_normal'] > 0)
        ]
        if len(valid_features) > 0:
            valid_features = classifier.create_labels_from_threshold(
                valid_features, force_column='force_normal'
            )
            actual_labels = valid_features['comfort_label'].values
            predicted_labels = predictions[valid_features.index]
            predicted_probs = probabilities[valid_features.index]
            
            accuracy = np.mean(actual_labels == predicted_labels) * 100
            
            print("\n" + "=" * 100)
            print("  PREDICTION vs ACTUAL (Samples with labels)")
            print("=" * 100)
            print(f"  Accuracy: {accuracy:.2f}%")
            print(f"\n{'Index':<8} {'Actual':<12} {'Predicted':<12} {'Prob(Comfort)':<15} {'Prob(Discomfort)':<18} {'Correct':<10}")
            print("-" * 100)
            
            for i in range(min(20, len(actual_labels))):
                actual = "Comfort" if actual_labels[i] == 0 else "Discomfort"
                predicted = "Comfort" if predicted_labels[i] == 0 else "Discomfort"
                prob_comfort = predicted_probs[i][0]
                prob_discomfort = predicted_probs[i][1]
                correct = "✓" if actual_labels[i] == predicted_labels[i] else "✗"
                
                print(f"{i:<8} {actual:<12} {predicted:<12} {prob_comfort:<15.4f} {prob_discomfort:<18.4f} {correct:<10}")
    
    return predictions, probabilities

def main():
    """Main function"""
    print_section("RUNNING PREDICTIONS WITH TRAINED MODELS", "=")
    
    # Load features
    print("Loading features from extracted_features.csv...")
    features_df = load_features_for_prediction()
    if features_df is None:
        return
    
    print(f"✓ Loaded {len(features_df)} feature windows")
    print(f"✓ Total features: {len([c for c in features_df.columns if c not in ['window_start', 'window_end', 'force_normal', 'dataset_id', 'file_path']])}")
    
    # Run regression predictions
    regression_predictions = run_regression_predictions(features_df)
    
    # Run binary predictions
    binary_predictions, binary_probabilities = run_binary_predictions(features_df)
    
    print_section("PREDICTIONS COMPLETE", "=")
    print("\nSummary:")
    print(f"  ✓ Regression predictions: {len(regression_predictions) if regression_predictions is not None else 0} samples")
    print(f"  ✓ Binary predictions: {len(binary_predictions) if binary_predictions is not None else 0} samples")
    print("\nModels are ready to use for new data predictions!")

if __name__ == '__main__':
    main()

