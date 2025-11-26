"""
ML Model for Force Classification/Regression
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, classification_report
import joblib
from typing import Tuple, Optional, Dict
import warnings
warnings.filterwarnings('ignore')


class ForceDetectionModel:
    """Machine learning model for force detection and classification"""
    
    def __init__(self, model_type: str = 'regression', n_estimators: int = 100):
        """
        Initialize model
        
        Args:
            model_type: 'regression' or 'classification'
            n_estimators: Number of trees in random forest
        """
        self.model_type = model_type
        self.n_estimators = n_estimators
        
        if model_type == 'regression':
            self.model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        else:
            self.model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        
        self.scaler = StandardScaler()
        self.feature_names = None
        self.is_trained = False
    
    def prepare_data(self, features_df: pd.DataFrame, 
                    target_column: str = 'force_normal') -> Tuple[np.ndarray, np.ndarray, list]:
        """
        Prepare data for training
        
        Args:
            features_df: DataFrame with features
            target_column: Name of target column
            
        Returns:
            Tuple of (X, y, feature_names)
        """
        # Remove non-feature columns
        exclude_cols = ['window_start', 'window_end', 'force_normal', 
                       'force_tangential', 'mean_stress', 'file_path']
        
        feature_cols = [col for col in features_df.columns if col not in exclude_cols]
        
        # Remove columns with all NaN or constant values
        valid_features = []
        for col in feature_cols:
            if features_df[col].notna().sum() > 0:
                if features_df[col].nunique() > 1:
                    valid_features.append(col)
        
        X = features_df[valid_features].fillna(0).values
        y = features_df[target_column].fillna(0).values if target_column in features_df.columns else np.zeros(len(X))
        
        self.feature_names = valid_features
        
        return X, y, valid_features
    
    def train(self, features_df: pd.DataFrame, 
             target_column: str = 'force_normal',
             test_size: float = 0.2,
             validation: bool = True) -> Dict:
        """
        Train the model
        
        Args:
            features_df: DataFrame with features and labels
            target_column: Name of target column
            test_size: Proportion of data for testing
            validation: Whether to perform cross-validation
            
        Returns:
            Dictionary with training metrics
        """
        # Prepare data
        X, y, feature_names = self.prepare_data(features_df, target_column)
        
        if len(X) == 0:
            raise ValueError("No valid features found")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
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
        
        metrics = {}
        
        if self.model_type == 'regression':
            metrics['train_mse'] = mean_squared_error(y_train, y_train_pred)
            metrics['train_mae'] = mean_absolute_error(y_train, y_train_pred)
            metrics['train_r2'] = r2_score(y_train, y_train_pred)
            metrics['test_mse'] = mean_squared_error(y_test, y_test_pred)
            metrics['test_mae'] = mean_absolute_error(y_test, y_test_pred)
            metrics['test_r2'] = r2_score(y_test, y_test_pred)
        else:
            from sklearn.metrics import accuracy_score, f1_score
            metrics['train_accuracy'] = accuracy_score(y_train, y_train_pred)
            metrics['test_accuracy'] = accuracy_score(y_test, y_test_pred)
            metrics['train_f1'] = f1_score(y_train, y_train_pred, average='weighted')
            metrics['test_f1'] = f1_score(y_test, y_test_pred, average='weighted')
        
        # Cross-validation if requested
        if validation:
            cv_scores = cross_val_score(
                self.model, X_train_scaled, y_train, 
                cv=5, scoring='r2' if self.model_type == 'regression' else 'accuracy'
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
        Make predictions
        
        Args:
            features_df: DataFrame with features
            
        Returns:
            Array of predictions
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        # Use same feature columns as training
        if self.feature_names is None:
            raise ValueError("Feature names not set. Model must be trained first.")
        
        X = features_df[self.feature_names].fillna(0).values
        X_scaled = self.scaler.transform(X)
        
        return self.model.predict(X_scaled)
    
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
            'model_type': self.model_type
        }, filepath)
    
    def load(self, filepath: str):
        """Load model from file"""
        data = joblib.load(filepath)
        self.model = data['model']
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        self.model_type = data['model_type']
        self.is_trained = True


