"""
Comfort vs Discomfort Binary Classifier
Predicts label 0 (comfortable) or label 1 (uncomfortable) based on comfort threshold
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, 
    f1_score, roc_auc_score, precision_score, recall_score
)
import joblib
from typing import Tuple, Optional, Dict
from src.comfort_threshold import ComfortThresholdDeterminer
import warnings
warnings.filterwarnings('ignore')


class ComfortClassifier:
    """Binary classifier for comfort (0) vs discomfort (1)"""
    
    def __init__(self, n_estimators: int = 100):
        """
        Initialize comfort classifier
        
        Args:
            n_estimators: Number of trees in random forest
        """
        self.n_estimators = n_estimators
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'  # Handle class imbalance
        )
        
        self.scaler = StandardScaler()
        self.feature_names = None
        self.threshold_determiner = ComfortThresholdDeterminer()
        self.comfort_threshold = None
        self.is_trained = False
    
    def create_labels_from_threshold(self, 
                                    features_df: pd.DataFrame,
                                    force_column: str = 'force_normal',
                                    threshold: Optional[float] = None) -> pd.DataFrame:
        """
        Create binary labels (0=comfortable, 1=uncomfortable) based on threshold
        
        Args:
            features_df: DataFrame with features and force values
            force_column: Name of force column
            threshold: Optional threshold value. If None, will be determined automatically
            
        Returns:
            DataFrame with 'comfort_label' column added
        """
        df = features_df.copy()
        
        if force_column not in df.columns:
            raise ValueError(f"Force column '{force_column}' not found")
        
        # Determine threshold if not provided
        if threshold is None:
            thresholds = self.threshold_determiner.determine_thresholds(
                df,
                force_column=force_column,
                stress_column='MeanStress' if 'MeanStress' in df.columns else None,
                strain_column='MeanStrain' if 'MeanStrain' in df.columns else None
            )
            threshold = thresholds['combined_threshold']
            self.comfort_threshold = threshold
        else:
            self.comfort_threshold = threshold
        
        # Create binary labels
        # 0 = comfortable (force <= threshold * 0.85)
        # 1 = uncomfortable (force > threshold * 0.85)
        comfort_zone = threshold * 0.85
        
        df['comfort_label'] = (df[force_column] > comfort_zone).astype(int)
        
        return df
    
    def prepare_data(self, features_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, list]:
        """
        Prepare data for training
        
        Args:
            features_df: DataFrame with features and comfort_label
            
        Returns:
            Tuple of (X, y, feature_names)
        """
        if 'comfort_label' not in features_df.columns:
            raise ValueError("comfort_label column not found. Call create_labels_from_threshold first.")
        
        # Remove non-feature columns
        exclude_cols = ['window_start', 'window_end', 'force_normal', 
                       'force_tangential', 'mean_stress', 'dataset_id', 
                       'file_path', 'comfort_label', 'MeanStress', 'MeanStrain']
        
        feature_cols = [col for col in features_df.columns if col not in exclude_cols]
        
        # Remove columns with all NaN or constant values
        valid_features = []
        for col in feature_cols:
            if features_df[col].notna().sum() > 0:
                if features_df[col].nunique() > 1:
                    valid_features.append(col)
        
        X = features_df[valid_features].fillna(0).values
        y = features_df['comfort_label'].values
        
        self.feature_names = valid_features
        
        return X, y, valid_features
    
    def train(self, features_df: pd.DataFrame,
             force_column: str = 'force_normal',
             threshold: Optional[float] = None,
             test_size: float = 0.2,
             validation: bool = True) -> Dict:
        """
        Train the binary classifier
        
        Args:
            features_df: DataFrame with features and force values
            force_column: Name of force column
            threshold: Optional threshold value
            test_size: Proportion of data for testing
            validation: Whether to perform cross-validation
            
        Returns:
            Dictionary with training metrics
        """
        # Create labels
        features_df = self.create_labels_from_threshold(
            features_df, force_column, threshold
        )
        
        # Check class distribution
        class_counts = features_df['comfort_label'].value_counts()
        print(f"Class distribution:")
        print(f"  Comfortable (0): {class_counts.get(0, 0)} samples")
        print(f"  Uncomfortable (1): {class_counts.get(1, 0)} samples")
        print(f"  Comfort threshold: {self.comfort_threshold:.4f}")
        print()
        
        # Prepare data
        X, y, feature_names = self.prepare_data(features_df)
        
        if len(X) == 0:
            raise ValueError("No valid features found")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True
        
        # Evaluate
        y_train_pred = self.model.predict(X_train_scaled)
        y_test_pred = self.model.predict(X_test_scaled)
        
        # Probabilities for ROC-AUC
        y_train_proba = self.model.predict_proba(X_train_scaled)[:, 1]
        y_test_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        metrics = {
            'train_accuracy': accuracy_score(y_train, y_train_pred),
            'test_accuracy': accuracy_score(y_test, y_test_pred),
            'train_f1': f1_score(y_train, y_train_pred, average='weighted'),
            'test_f1': f1_score(y_test, y_test_pred, average='weighted'),
            'train_precision': precision_score(y_train, y_train_pred, average='weighted', zero_division=0),
            'test_precision': precision_score(y_test, y_test_pred, average='weighted', zero_division=0),
            'train_recall': recall_score(y_train, y_train_pred, average='weighted', zero_division=0),
            'test_recall': recall_score(y_test, y_test_pred, average='weighted', zero_division=0),
        }
        
        # ROC-AUC if both classes present
        if len(np.unique(y_train)) > 1 and len(np.unique(y_test)) > 1:
            metrics['train_roc_auc'] = roc_auc_score(y_train, y_train_proba)
            metrics['test_roc_auc'] = roc_auc_score(y_test, y_test_proba)
        
        # Confusion matrix
        metrics['confusion_matrix_train'] = confusion_matrix(y_train, y_train_pred).tolist()
        metrics['confusion_matrix_test'] = confusion_matrix(y_test, y_test_pred).tolist()
        
        # Classification report
        metrics['classification_report_train'] = classification_report(y_train, y_train_pred)
        metrics['classification_report_test'] = classification_report(y_test, y_test_pred)
        
        # Cross-validation if requested
        if validation:
            cv_scores = cross_val_score(
                self.model, X_train_scaled, y_train, 
                cv=5, scoring='f1_weighted'
            )
            metrics['cv_mean'] = cv_scores.mean()
            metrics['cv_std'] = cv_scores.std()
        
        # Feature importance
        if hasattr(self.model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            metrics['top_features'] = feature_importance.head(20).to_dict('records')
        
        return metrics
    
    def predict(self, features_df: pd.DataFrame) -> np.ndarray:
        """
        Make predictions (0=comfortable, 1=uncomfortable)
        
        Args:
            features_df: DataFrame with features
            
        Returns:
            Array of predictions (0 or 1)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        if self.feature_names is None:
            raise ValueError("Feature names not set. Model must be trained first.")
        
        X = features_df[self.feature_names].fillna(0).values
        X_scaled = self.scaler.transform(X)
        
        return self.model.predict(X_scaled)
    
    def predict_proba(self, features_df: pd.DataFrame) -> np.ndarray:
        """
        Get prediction probabilities
        
        Args:
            features_df: DataFrame with features
            
        Returns:
            Array of probabilities [P(comfortable), P(uncomfortable)]
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        if self.feature_names is None:
            raise ValueError("Feature names not set. Model must be trained first.")
        
        X = features_df[self.feature_names].fillna(0).values
        X_scaled = self.scaler.transform(X)
        
        return self.model.predict_proba(X_scaled)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance
        
        Returns:
            DataFrame with feature importance
        """
        if not self.is_trained or self.feature_names is None:
            return pd.DataFrame()
        
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
    
    def save(self, filepath: str):
        """Save model to file"""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'comfort_threshold': self.comfort_threshold
        }, filepath)
    
    def load(self, filepath: str):
        """Load model from file"""
        data = joblib.load(filepath)
        self.model = data['model']
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        self.comfort_threshold = data.get('comfort_threshold', None)
        self.is_trained = True

