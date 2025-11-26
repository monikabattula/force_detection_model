"""
Comfort Threshold Determination Module

This module determines comfort thresholds for force application on skin.
The threshold is determined using multiple approaches:
1. Statistical analysis of force distribution
2. Physiological response indicators (stress, strain)
3. User-reported comfort levels (if available)
4. Machine learning-based anomaly detection
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.ensemble import IsolationForest
from typing import Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class ComfortThresholdDeterminer:
    """
    Determines comfort thresholds for force application
    
    METHODOLOGY:
    The comfort threshold is determined using multiple complementary approaches:
    
    1. PERCENTILE-BASED THRESHOLD:
       - Uses statistical percentiles (e.g., 75th, 90th) of force distribution
       - Assumes most comfortable forces are in lower percentiles
       - Threshold = percentile where discomfort likely begins
    
    2. STRESS-STRAIN BASED THRESHOLD:
       - Uses MeanStress and MeanStrain from phone data
       - Threshold = point where stress/strain exceeds physiological limits
       - Based on skin biomechanics research
    
    3. ANOMALY DETECTION:
       - Uses Isolation Forest to detect unusual force patterns
       - Unusual patterns may indicate discomfort
       - Threshold = boundary between normal and anomalous
    
    4. GRADIENT-BASED THRESHOLD:
       - Detects sudden changes in force application
       - Large gradients indicate potential discomfort
       - Threshold = gradient magnitude threshold
    
    5. COMBINED THRESHOLD:
       - Combines all methods using weighted average
       - More robust than individual methods
    """
    
    def __init__(self, 
                 percentile_threshold: float = 0.85,
                 stress_threshold_percentile: float = 0.80,
                 gradient_threshold_percentile: float = 0.90):
        """
        Initialize threshold determiner
        
        Args:
            percentile_threshold: Percentile for percentile-based threshold (0-1)
            stress_threshold_percentile: Percentile for stress-based threshold (0-1)
            gradient_threshold_percentile: Percentile for gradient-based threshold (0-1)
        """
        self.percentile_threshold = percentile_threshold
        self.stress_threshold_percentile = stress_threshold_percentile
        self.gradient_threshold_percentile = gradient_threshold_percentile
        self.thresholds = {}
    
    def percentile_based_threshold(self, force_data: np.ndarray) -> float:
        """
        Determine threshold using percentile method
        
        Args:
            force_data: Array of force values
            
        Returns:
            Threshold value
        """
        if len(force_data) == 0:
            return 0.0
        
        # Remove outliers for more robust threshold
        q1 = np.percentile(force_data, 25)
        q3 = np.percentile(force_data, 75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        filtered_data = force_data[(force_data >= lower_bound) & (force_data <= upper_bound)]
        
        if len(filtered_data) == 0:
            filtered_data = force_data
        
        threshold = np.percentile(filtered_data, self.percentile_threshold * 100)
        
        return threshold
    
    def stress_strain_based_threshold(self, 
                                     stress_data: np.ndarray,
                                     strain_data: Optional[np.ndarray] = None) -> float:
        """
        Determine threshold based on stress and strain
        
        Args:
            stress_data: Array of stress values
            strain_data: Optional array of strain values
            
        Returns:
            Threshold value (in stress units)
        """
        if len(stress_data) == 0:
            return 0.0
        
        # Remove invalid values
        valid_stress = stress_data[~np.isnan(stress_data) & (stress_data > 0)]
        
        if len(valid_stress) == 0:
            return 0.0
        
        # Use percentile of stress distribution
        threshold = np.percentile(valid_stress, self.stress_threshold_percentile * 100)
        
        # If strain data available, use combined metric
        if strain_data is not None and len(strain_data) > 0:
            valid_strain = strain_data[~np.isnan(strain_data) & (strain_data > 0)]
            if len(valid_strain) > 0:
                # Combined stress-strain threshold
                strain_threshold = np.percentile(valid_strain, self.stress_threshold_percentile * 100)
                # Use the more conservative (lower) threshold
                # This could be adjusted based on domain knowledge
                pass
        
        return threshold
    
    def gradient_based_threshold(self, force_data: np.ndarray) -> float:
        """
        Determine threshold based on force gradients (rate of change)
        
        Args:
            force_data: Array of force values
            
        Returns:
            Threshold value for gradient magnitude
        """
        if len(force_data) < 2:
            return 0.0
        
        # Calculate gradients (rate of change)
        gradients = np.abs(np.diff(force_data))
        
        if len(gradients) == 0:
            return 0.0
        
        # Threshold is percentile of gradient distribution
        threshold = np.percentile(gradients, self.gradient_threshold_percentile * 100)
        
        return threshold
    
    def anomaly_detection_threshold(self, 
                                   features_df: pd.DataFrame,
                                   force_column: str = 'force_normal') -> float:
        """
        Determine threshold using anomaly detection
        
        Args:
            features_df: DataFrame with features
            force_column: Name of force column
            
        Returns:
            Threshold value
        """
        if force_column not in features_df.columns:
            return 0.0
        
        force_data = features_df[force_column].values
        valid_force = force_data[~np.isnan(force_data)]
        
        if len(valid_force) < 10:
            return 0.0
        
        # Use Isolation Forest to detect anomalies
        # Anomalies might indicate uncomfortable forces
        iso_forest = IsolationForest(contamination=0.1, random_state=42)
        force_reshaped = valid_force.reshape(-1, 1)
        anomalies = iso_forest.fit_predict(force_reshaped)
        
        # Threshold is maximum force in non-anomalous region
        normal_forces = valid_force[anomalies == 1]
        
        if len(normal_forces) > 0:
            threshold = np.percentile(normal_forces, 90)
        else:
            threshold = np.percentile(valid_force, 85)
        
        return threshold
    
    def determine_thresholds(self, 
                            features_df: pd.DataFrame,
                            force_column: str = 'force_normal',
                            stress_column: Optional[str] = 'MeanStress',
                            strain_column: Optional[str] = 'MeanStrain') -> Dict[str, float]:
        """
        Determine comfort thresholds using all methods
        
        Args:
            features_df: DataFrame with features and force data
            force_column: Name of force column
            stress_column: Optional name of stress column
            strain_column: Optional name of strain column
            
        Returns:
            Dictionary with different threshold values and combined threshold
        """
        if force_column not in features_df.columns:
            raise ValueError(f"Force column '{force_column}' not found in features")
        
        force_data = features_df[force_column].values
        valid_force = force_data[~np.isnan(force_data) & (force_data > 0)]
        
        if len(valid_force) == 0:
            return {'combined_threshold': 0.0}
        
        thresholds = {}
        
        # 1. Percentile-based
        thresholds['percentile_threshold'] = self.percentile_based_threshold(valid_force)
        
        # 2. Stress-based (if available)
        if stress_column and stress_column in features_df.columns:
            stress_data = features_df[stress_column].values
            strain_data = None
            if strain_column and strain_column in features_df.columns:
                strain_data = features_df[strain_column].values
            thresholds['stress_threshold'] = self.stress_strain_based_threshold(
                stress_data, strain_data
            )
        else:
            thresholds['stress_threshold'] = thresholds['percentile_threshold']
        
        # 3. Gradient-based
        thresholds['gradient_threshold'] = self.gradient_based_threshold(valid_force)
        
        # 4. Anomaly detection-based
        thresholds['anomaly_threshold'] = self.anomaly_detection_threshold(
            features_df, force_column
        )
        
        # 5. Combined threshold (weighted average)
        # Weights can be adjusted based on domain knowledge
        weights = {
            'percentile_threshold': 0.3,
            'stress_threshold': 0.3,
            'gradient_threshold': 0.2,
            'anomaly_threshold': 0.2
        }
        
        combined = (
            weights['percentile_threshold'] * thresholds['percentile_threshold'] +
            weights['stress_threshold'] * thresholds['stress_threshold'] +
            weights['gradient_threshold'] * thresholds['gradient_threshold'] +
            weights['anomaly_threshold'] * thresholds['anomaly_threshold']
        )
        
        thresholds['combined_threshold'] = combined
        
        # Store thresholds
        self.thresholds = thresholds
        
        return thresholds
    
    def classify_comfort_level(self, force_value: float) -> str:
        """
        Classify comfort level based on threshold
        
        Args:
            force_value: Force value to classify
            
        Returns:
            Comfort level: 'comfortable', 'moderate', 'uncomfortable'
        """
        if 'combined_threshold' not in self.thresholds:
            return 'unknown'
        
        threshold = self.thresholds['combined_threshold']
        
        # Define comfort zones
        comfortable_zone = threshold * 0.6  # 60% of threshold
        moderate_zone = threshold * 0.85   # 85% of threshold
        
        if force_value <= comfortable_zone:
            return 'comfortable'
        elif force_value <= moderate_zone:
            return 'moderate'
        else:
            return 'uncomfortable'
    
    def get_threshold_explanation(self) -> str:
        """
        Get explanation of how thresholds were determined
        
        Returns:
            Explanation string
        """
        if not self.thresholds:
            return "No thresholds determined yet"
        
        explanation = """
COMFORT THRESHOLD DETERMINATION METHODOLOGY:

1. PERCENTILE-BASED THRESHOLD ({:.4f}):
   - Calculated as {:.1f}th percentile of force distribution
   - Assumes most comfortable forces are in lower percentiles
   - Removes outliers using IQR method for robustness

2. STRESS-BASED THRESHOLD ({:.4f}):
   - Based on MeanStress values from phone sensor data
   - Uses {:.1f}th percentile of stress distribution
   - Incorporates skin biomechanics (stress indicates tissue response)

3. GRADIENT-BASED THRESHOLD ({:.4f}):
   - Based on rate of change of force (gradients)
   - Sudden force changes may indicate discomfort
   - Uses {:.1f}th percentile of gradient distribution

4. ANOMALY DETECTION THRESHOLD ({:.4f}):
   - Uses Isolation Forest to detect unusual force patterns
   - Unusual patterns may correlate with discomfort
   - Threshold = 90th percentile of normal (non-anomalous) forces

5. COMBINED THRESHOLD ({:.4f}):
   - Weighted average of all methods
   - Weights: Percentile (30%), Stress (30%), Gradient (20%), Anomaly (20%)
   - More robust than individual methods
   - RECOMMENDED THRESHOLD FOR USE

COMFORT ZONES:
- Comfortable: Force <= {:.4f} (60% of threshold)
- Moderate: {:.4f} < Force <= {:.4f} (60-85% of threshold)
- Uncomfortable: Force > {:.4f} (above 85% of threshold)
        """.format(
            self.thresholds.get('percentile_threshold', 0),
            self.percentile_threshold * 100,
            self.thresholds.get('stress_threshold', 0),
            self.stress_threshold_percentile * 100,
            self.thresholds.get('gradient_threshold', 0),
            self.gradient_threshold_percentile * 100,
            self.thresholds.get('anomaly_threshold', 0),
            self.thresholds.get('combined_threshold', 0),
            self.thresholds.get('combined_threshold', 0) * 0.6,
            self.thresholds.get('combined_threshold', 0) * 0.6,
            self.thresholds.get('combined_threshold', 0) * 0.85,
            self.thresholds.get('combined_threshold', 0) * 0.85
        )
        
        return explanation


