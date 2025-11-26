"""
Main Execution Script for Force Detection Model
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import DataLoader
from src.preprocessing import IMUPreprocessor
from src.feature_extraction import FeatureExtractor
from src.model import ForceDetectionModel
from src.comfort_threshold import ComfortThresholdDeterminer
from src.comfort_classifier import ComfortClassifier


def main():
    """Main execution function"""
    
    parser = argparse.ArgumentParser(description='Force Detection Model')
    parser.add_argument('--imu_path', type=str, 
                       default=os.path.expanduser('~/Downloads/Actual Experimets 2'),
                       help='Path to IMU data directory')
    parser.add_argument('--phone_path', type=str,
                       default=os.path.expanduser('~/Downloads/Phone_10-24-2025'),
                       help='Path to Phone data directory')
    parser.add_argument('--output_dir', type=str, default='./results',
                       help='Output directory for results')
    parser.add_argument('--model_type', type=str, default='regression',
                       choices=['regression', 'classification', 'comfort_binary'],
                       help='Model type: regression, classification, or comfort_binary (0=comfort, 1=discomfort)')
    parser.add_argument('--window_size', type=int, default=100,
                       help='Window size for feature extraction')
    parser.add_argument('--sampling_rate', type=float, default=100.0,
                       help='Target sampling rate (Hz)')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("FORCE DETECTION MODEL - EXECUTION")
    print("=" * 80)
    print()
    
    # Step 1: Load Data
    print("Step 1: Loading data...")
    print("-" * 80)
    data_loader = DataLoader(args.imu_path, args.phone_path)
    imu_data_list, phone_timeseries_list, phone_poi_list = data_loader.load_all_data()
    
    if len(imu_data_list) == 0:
        print("ERROR: No IMU data found!")
        return
    
    print(f"Loaded {len(imu_data_list)} IMU datasets")
    print(f"Loaded {len(phone_timeseries_list)} Phone timeseries datasets")
    print(f"Loaded {len(phone_poi_list)} Phone POI datasets")
    print()
    
    # Step 2: Preprocessing
    print("Step 2: Preprocessing IMU data...")
    print("-" * 80)
    preprocessor = IMUPreprocessor(
        sampling_rate=args.sampling_rate,
        lowpass_cutoff=20.0,
        highpass_cutoff=0.5
    )
    
    all_features_list = []
    
    for idx, imu_data in enumerate(tqdm(imu_data_list, desc="Processing IMU files")):
        # Preprocess IMU data
        processed_imu = preprocessor.preprocess_imu_data(imu_data)
        
        # Try to synchronize with phone data if available
        phone_data = pd.DataFrame()
        if idx < len(phone_timeseries_list):
            phone_data = phone_timeseries_list[idx]
            processed_imu, phone_data = preprocessor.synchronize_with_phone_data(
                processed_imu, phone_data
            )
        
        # Step 3: Feature Extraction
        feature_extractor = FeatureExtractor(
            window_size=args.window_size,
            overlap=0.5
        )
        
        features_df = feature_extractor.extract_features(
            processed_imu,
            phone_data if not phone_data.empty else None,
            sampling_rate=args.sampling_rate
        )
        
        if not features_df.empty:
            features_df['dataset_id'] = idx
            all_features_list.append(features_df)
    
    if len(all_features_list) == 0:
        print("ERROR: No features extracted!")
        return
    
    # Combine all features
    all_features = pd.concat(all_features_list, ignore_index=True)
    print(f"Extracted features from {len(all_features)} windows")
    print(f"Total number of features: {len([c for c in all_features.columns if c not in ['window_start', 'window_end', 'force_normal', 'force_tangential', 'mean_stress', 'dataset_id', 'file_path']])}")
    print()
    
    # Save features
    features_file = output_dir / 'extracted_features.csv'
    all_features.to_csv(features_file, index=False)
    print(f"Saved features to {features_file}")
    print()
    
    # Step 4: Train Model (if we have labels)
    if 'force_normal' in all_features.columns:
        print("Step 4: Training model...")
        print("-" * 80)
        
        # Remove rows with invalid labels
        valid_features = all_features[
            (all_features['force_normal'].notna()) & 
            (all_features['force_normal'] > 0)
        ].copy()
        
        if len(valid_features) > 0:
            # Check if user wants binary comfort classification
            if args.model_type == 'comfort_binary':
                print("Training BINARY COMFORT CLASSIFIER (0=Comfortable, 1=Uncomfortable)...")
                print()
                
                classifier = ComfortClassifier()
                metrics = classifier.train(valid_features, force_column='force_normal')
                
                print("\nTraining Metrics:")
                print(f"  Train Accuracy: {metrics['train_accuracy']:.4f}")
                print(f"  Test Accuracy: {metrics['test_accuracy']:.4f}")
                print(f"  Train F1-Score: {metrics['train_f1']:.4f}")
                print(f"  Test F1-Score: {metrics['test_f1']:.4f}")
                
                if 'train_roc_auc' in metrics:
                    print(f"  Train ROC-AUC: {metrics['train_roc_auc']:.4f}")
                    print(f"  Test ROC-AUC: {metrics['test_roc_auc']:.4f}")
                
                if 'cv_mean' in metrics:
                    print(f"  CV F1-Score: {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
                
                print("\nConfusion Matrix (Test Set):")
                cm = metrics['confusion_matrix_test']
                print(f"                Predicted")
                print(f"              Comfort  Discomfort")
                print(f"  Actual Comfort  {cm[0][0]:4d}      {cm[0][1]:4d}")
                print(f"  Actual Discomfort {cm[1][0]:4d}      {cm[1][1]:4d}")
                
                print("\nClassification Report (Test Set):")
                print(metrics['classification_report_test'])
                
                if 'top_features' in metrics:
                    print("\nTop 10 Most Important Features:")
                    for i, feat in enumerate(metrics['top_features'][:10], 1):
                        print(f"  {i}. {feat['feature']}: {feat['importance']:.4f}")
                
                # Save model
                model_file = output_dir / 'comfort_classifier.pkl'
                classifier.save(str(model_file))
                print(f"\nSaved classifier to {model_file}")
                print(f"Comfort threshold used: {classifier.comfort_threshold:.4f}")
                print()
                
                # Test predictions
                print("Step 6: Testing binary predictions...")
                print("-" * 80)
                sample_features = valid_features.head(10)
                predictions = classifier.predict(sample_features)
                probabilities = classifier.predict_proba(sample_features)
                
                print("\nSample Predictions:")
                print("  Actual Force | Predicted | Probability | Comfort Level")
                print("  " + "-" * 60)
                for idx, row in sample_features.iterrows():
                    actual = row['force_normal']
                    pred_idx = list(sample_features.index).index(idx)
                    pred = predictions[pred_idx]
                    prob_comfort = probabilities[pred_idx][0]
                    prob_discomfort = probabilities[pred_idx][1]
                    comfort_level = "Comfortable" if pred == 0 else "Uncomfortable"
                    print(f"  {actual:12.4f} | {pred:8d} | {prob_comfort:.2f}/{prob_discomfort:.2f} | {comfort_level}")
                print()
                
            else:
                # Original regression/classification model
                model = ForceDetectionModel(model_type=args.model_type)
                
                print(f"Training on {len(valid_features)} samples...")
                metrics = model.train(valid_features, target_column='force_normal')
                
                print("\nTraining Metrics:")
                for key, value in metrics.items():
                    if key not in ['top_features', 'classification_report_train', 'classification_report_test']:
                        print(f"  {key}: {value:.4f}")
                
                if 'top_features' in metrics:
                    print("\nTop 10 Most Important Features:")
                    for i, feat in enumerate(metrics['top_features'][:10], 1):
                        print(f"  {i}. {feat['feature']}: {feat['importance']:.4f}")
                
                # Save model
                model_file = output_dir / 'force_detection_model.pkl'
                model.save(str(model_file))
                print(f"\nSaved model to {model_file}")
                print()
            
            # Step 5: Determine Comfort Thresholds (only if not using binary classifier)
            if args.model_type != 'comfort_binary':
                print("Step 5: Determining comfort thresholds...")
                print("-" * 80)
                
                threshold_determiner = ComfortThresholdDeterminer()
                thresholds = threshold_determiner.determine_thresholds(
                    valid_features,
                    force_column='force_normal',
                    stress_column='MeanStress' if 'MeanStress' in valid_features.columns else None,
                    strain_column='MeanStrain' if 'MeanStrain' in valid_features.columns else None
                )
                
                print("\nComfort Thresholds:")
                for key, value in thresholds.items():
                    print(f"  {key}: {value:.4f}")
                print()
                
                # Get explanation
                explanation = threshold_determiner.get_threshold_explanation()
                print(explanation)
                
                # Save thresholds
                thresholds_file = output_dir / 'comfort_thresholds.txt'
                with open(thresholds_file, 'w') as f:
                    f.write("COMFORT THRESHOLDS\n")
                    f.write("=" * 80 + "\n\n")
                    for key, value in thresholds.items():
                        f.write(f"{key}: {value:.4f}\n")
                    f.write("\n" + explanation)
                print(f"Saved thresholds to {thresholds_file}")
                print()
                
                # Test predictions on sample data
                print("Step 6: Testing predictions...")
                print("-" * 80)
                sample_features = valid_features.head(10)
                predictions = model.predict(sample_features)
                
                print("\nSample Predictions:")
                print("  Actual Force | Predicted Force | Comfort Level")
                print("  " + "-" * 50)
                for idx, row in sample_features.iterrows():
                    actual = row['force_normal']
                    predicted = predictions[list(sample_features.index).index(idx)]
                    comfort = threshold_determiner.classify_comfort_level(predicted)
                    print(f"  {actual:12.4f} | {predicted:14.4f} | {comfort}")
                print()
        else:
            print("WARNING: No valid labels found. Skipping model training.")
            print("Model will be trained when force labels are available.")
    else:
        print("Step 4: No force labels found in data.")
        print("Model training requires 'force_normal' column in features.")
        print("Please ensure phone data is properly synchronized with IMU data.")
    
    print("=" * 80)
    print("EXECUTION COMPLETE")
    print("=" * 80)
    print(f"\nResults saved to: {output_dir}")
    print("\nNext steps:")
    print("1. Review extracted_features.csv")
    print("2. If labels are available, model will be trained automatically")
    print("3. Use comfort_thresholds.txt to understand threshold determination")
    print("4. Use the trained model for predictions on new data")


if __name__ == '__main__':
    main()

