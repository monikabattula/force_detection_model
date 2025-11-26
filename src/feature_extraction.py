"""
Feature Extraction Module
Extracts multiple metrics from IMU data to differentiate forces
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')


class FeatureExtractor:
    """Extracts features from IMU data for force classification"""
    
    def __init__(self, window_size: int = 100, overlap: float = 0.5):
        """
        Initialize feature extractor
        
        Args:
            window_size: Size of sliding window for feature extraction
            overlap: Overlap ratio between windows (0-1)
        """
        self.window_size = window_size
        self.overlap = overlap
        self.step_size = int(window_size * (1 - overlap))
    
    def extract_statistical_features(self, data: np.ndarray) -> Dict[str, float]:
        """
        Extract statistical features from data
        
        Args:
            data: Input data array
            
        Returns:
            Dictionary of statistical features
        """
        if len(data) == 0:
            return {}
        
        features = {
            'mean': np.mean(data),
            'std': np.std(data),
            'var': np.var(data),
            'min': np.min(data),
            'max': np.max(data),
            'range': np.max(data) - np.min(data),
            'median': np.median(data),
            'q25': np.percentile(data, 25),
            'q75': np.percentile(data, 75),
            'iqr': np.percentile(data, 75) - np.percentile(data, 25),
            'skewness': stats.skew(data),
            'kurtosis': stats.kurtosis(data),
            'rms': np.sqrt(np.mean(data**2)),
            'mad': np.median(np.abs(data - np.median(data))),  # Median Absolute Deviation
        }
        
        return features
    
    def extract_frequency_features(self, data: np.ndarray, sampling_rate: float) -> Dict[str, float]:
        """
        Extract frequency domain features
        
        Args:
            data: Input data array
            sampling_rate: Sampling rate in Hz
            
        Returns:
            Dictionary of frequency features
        """
        if len(data) < 4:
            return {}
        
        # Compute FFT
        fft_vals = np.abs(fft(data))
        freqs = fftfreq(len(data), 1/sampling_rate)
        
        # Only use positive frequencies
        positive_freq_idx = freqs > 0
        fft_vals = fft_vals[positive_freq_idx]
        freqs = freqs[positive_freq_idx]
        
        if len(fft_vals) == 0:
            return {}
        
        features = {
            'dominant_freq': freqs[np.argmax(fft_vals)],
            'spectral_centroid': np.sum(freqs * fft_vals) / (np.sum(fft_vals) + 1e-10),
            'spectral_spread': np.sqrt(np.sum(((freqs - np.sum(freqs * fft_vals) / (np.sum(fft_vals) + 1e-10))**2) * fft_vals) / (np.sum(fft_vals) + 1e-10)),
            'spectral_energy': np.sum(fft_vals**2),
            'spectral_entropy': -np.sum((fft_vals / (np.sum(fft_vals) + 1e-10)) * np.log(fft_vals / (np.sum(fft_vals) + 1e-10) + 1e-10)),
        }
        
        # Power in different frequency bands
        low_freq_mask = (freqs >= 0) & (freqs < 5)
        mid_freq_mask = (freqs >= 5) & (freqs < 15)
        high_freq_mask = freqs >= 15
        
        features['power_low'] = np.sum(fft_vals[low_freq_mask]**2) if np.any(low_freq_mask) else 0
        features['power_mid'] = np.sum(fft_vals[mid_freq_mask]**2) if np.any(mid_freq_mask) else 0
        features['power_high'] = np.sum(fft_vals[high_freq_mask]**2) if np.any(high_freq_mask) else 0
        
        return features
    
    def extract_time_domain_features(self, data: np.ndarray) -> Dict[str, float]:
        """
        Extract time domain features
        
        Args:
            data: Input data array
            
        Returns:
            Dictionary of time domain features
        """
        if len(data) < 2:
            return {}
        
        # Zero crossing rate
        zero_crossings = np.where(np.diff(np.signbit(data)))[0]
        zcr = len(zero_crossings) / len(data) if len(data) > 0 else 0
        
        # Peak features
        peaks, properties = find_peaks(np.abs(data), height=np.std(data) * 0.5)
        
        features = {
            'zero_crossing_rate': zcr,
            'num_peaks': len(peaks),
            'peak_mean': np.mean(np.abs(data[peaks])) if len(peaks) > 0 else 0,
            'peak_std': np.std(np.abs(data[peaks])) if len(peaks) > 0 else 0,
        }
        
        # Autocorrelation features
        if len(data) > 1:
            autocorr = np.correlate(data, data, mode='full')
            autocorr = autocorr[len(autocorr)//2:]
            autocorr = autocorr / (autocorr[0] + 1e-10)
            features['autocorr_first_peak'] = autocorr[1] if len(autocorr) > 1 else 0
        
        # Rate of change
        if len(data) > 1:
            diff = np.diff(data)
            features['mean_diff'] = np.mean(diff)
            features['std_diff'] = np.std(diff)
            features['max_diff'] = np.max(np.abs(diff))
        
        return features
    
    def extract_correlation_features(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Dict[str, float]:
        """
        Extract correlation features between axes
        
        Args:
            x, y, z: Component arrays
            
        Returns:
            Dictionary of correlation features
        """
        if len(x) < 2 or len(y) < 2 or len(z) < 2:
            return {}
        
        features = {
            'corr_xy': np.corrcoef(x, y)[0, 1] if not (np.isnan(x).any() or np.isnan(y).any()) else 0,
            'corr_xz': np.corrcoef(x, z)[0, 1] if not (np.isnan(x).any() or np.isnan(z).any()) else 0,
            'corr_yz': np.corrcoef(y, z)[0, 1] if not (np.isnan(y).any() or np.isnan(z).any()) else 0,
        }
        
        # Cross-axis variance ratios
        features['var_ratio_xy'] = np.var(x) / (np.var(y) + 1e-10)
        features['var_ratio_xz'] = np.var(x) / (np.var(z) + 1e-10)
        features['var_ratio_yz'] = np.var(y) / (np.var(z) + 1e-10)
        
        return features
    
    def extract_force_specific_features(self, acc_data: pd.DataFrame, 
                                       gyr_data: pd.DataFrame) -> Dict[str, float]:
        """
        Extract force-specific features from accelerometer and gyroscope
        
        Args:
            acc_data: Accelerometer DataFrame
            gyr_data: Gyroscope DataFrame
            
        Returns:
            Dictionary of force-specific features
        """
        features = {}
        
        # Acceleration-based features
        if not acc_data.empty and 'magnitude' in acc_data.columns:
            acc_mag = acc_data['magnitude'].values
            
            # Jerk (rate of change of acceleration) - indicates force changes
            if len(acc_mag) > 1:
                jerk = np.diff(acc_mag)
                features['jerk_mean'] = np.mean(np.abs(jerk))
                features['jerk_std'] = np.std(jerk)
                features['jerk_max'] = np.max(np.abs(jerk))
            
            # Impact detection (sudden changes)
            if len(acc_mag) > 10:
                rolling_std = pd.Series(acc_mag).rolling(window=10, min_periods=1).std()
                features['impact_score'] = np.max(rolling_std) / (np.mean(rolling_std) + 1e-10)
        
        # Gyroscope-based features (rotation indicates different force application)
        if not gyr_data.empty and 'magnitude' in gyr_data.columns:
            gyr_mag = gyr_data['magnitude'].values
            features['gyr_magnitude_mean'] = np.mean(gyr_mag)
            features['gyr_magnitude_std'] = np.std(gyr_mag)
            features['gyr_magnitude_max'] = np.max(gyr_mag)
        
        # Combined acc-gyr features
        if (not acc_data.empty and not gyr_data.empty and 
            'magnitude' in acc_data.columns and 'magnitude' in gyr_data.columns):
            acc_mag = acc_data['magnitude'].values
            gyr_mag = gyr_data['magnitude'].values
            
            # Align lengths
            min_len = min(len(acc_mag), len(gyr_mag))
            if min_len > 0:
                acc_mag = acc_mag[:min_len]
                gyr_mag = gyr_mag[:min_len]
                features['acc_gyr_ratio'] = np.mean(acc_mag) / (np.mean(gyr_mag) + 1e-10)
        
        return features
    
    def extract_features_from_window(self, 
                                    imu_data: Dict[str, pd.DataFrame],
                                    start_idx: int,
                                    end_idx: int,
                                    sampling_rate: float) -> Dict[str, float]:
        """
        Extract all features from a window of IMU data
        
        Args:
            imu_data: Dictionary with 'ACC', 'GYR', 'MAG' DataFrames
            start_idx: Start index of window
            end_idx: End index of window
            sampling_rate: Sampling rate in Hz
            
        Returns:
            Dictionary of all extracted features
        """
        all_features = {}
        
        # Extract features for each sensor type
        for sensor_type in ['ACC', 'GYR', 'MAG']:
            if sensor_type in imu_data and not imu_data[sensor_type].empty:
                sensor_df = imu_data[sensor_type]
                
                if len(sensor_df) > end_idx:
                    window_df = sensor_df.iloc[start_idx:end_idx]
                    
                    # Extract features for each axis
                    for axis in ['x', 'y', 'z', 'magnitude']:
                        if axis in window_df.columns:
                            axis_data = window_df[axis].values
                            
                            # Statistical features
                            stat_features = self.extract_statistical_features(axis_data)
                            for key, val in stat_features.items():
                                all_features[f'{sensor_type}_{axis}_{key}'] = val
                            
                            # Frequency features
                            freq_features = self.extract_frequency_features(axis_data, sampling_rate)
                            for key, val in freq_features.items():
                                all_features[f'{sensor_type}_{axis}_{key}'] = val
                            
                            # Time domain features
                            time_features = self.extract_time_domain_features(axis_data)
                            for key, val in time_features.items():
                                all_features[f'{sensor_type}_{axis}_{key}'] = val
                    
                    # Correlation features for x, y, z
                    if all(col in window_df.columns for col in ['x', 'y', 'z']):
                        corr_features = self.extract_correlation_features(
                            window_df['x'].values,
                            window_df['y'].values,
                            window_df['z'].values
                        )
                        for key, val in corr_features.items():
                            all_features[f'{sensor_type}_{key}'] = val
        
        # Force-specific features
        acc_data = imu_data.get('ACC', pd.DataFrame())
        gyr_data = imu_data.get('GYR', pd.DataFrame())
        
        if not acc_data.empty and len(acc_data) > end_idx:
            acc_window = acc_data.iloc[start_idx:end_idx]
        else:
            acc_window = pd.DataFrame()
        
        if not gyr_data.empty and len(gyr_data) > end_idx:
            gyr_window = gyr_data.iloc[start_idx:end_idx]
        else:
            gyr_window = pd.DataFrame()
        
        force_features = self.extract_force_specific_features(acc_window, gyr_window)
        for key, val in force_features.items():
            all_features[key] = val
        
        return all_features
    
    def extract_features(self, 
                        imu_data: Dict[str, pd.DataFrame],
                        phone_data: Optional[pd.DataFrame] = None,
                        sampling_rate: float = 100.0) -> pd.DataFrame:
        """
        Extract features from IMU data using sliding windows
        
        Args:
            imu_data: Preprocessed IMU data dictionary
            phone_data: Optional phone data for labels
            sampling_rate: Sampling rate in Hz
            
        Returns:
            DataFrame with extracted features and optional labels
        """
        # Find the minimum length across all sensors
        min_length = float('inf')
        for sensor_df in imu_data.values():
            if not sensor_df.empty:
                min_length = min(min_length, len(sensor_df))
        
        if min_length == float('inf') or min_length < self.window_size:
            return pd.DataFrame()
        
        # Extract features using sliding windows
        features_list = []
        
        for start_idx in range(0, min_length - self.window_size + 1, self.step_size):
            end_idx = start_idx + self.window_size
            
            # Extract features from window
            window_features = self.extract_features_from_window(
                imu_data, start_idx, end_idx, sampling_rate
            )
            
            # Add window metadata
            window_features['window_start'] = start_idx
            window_features['window_end'] = end_idx
            
            # Add labels from phone data if available
            if phone_data is not None and not phone_data.empty and 'Fn' in phone_data.columns:
                # Find corresponding phone data point
                # This is a simplified mapping - you may need to adjust based on your data
                phone_idx = min(start_idx, len(phone_data) - 1)
                window_features['force_normal'] = phone_data.iloc[phone_idx]['Fn'] if 'Fn' in phone_data.columns else 0
                window_features['force_tangential'] = phone_data.iloc[phone_idx]['Ft'] if 'Ft' in phone_data.columns else 0
                window_features['mean_stress'] = phone_data.iloc[phone_idx]['MeanStress'] if 'MeanStress' in phone_data.columns else 0
            
            features_list.append(window_features)
        
        if not features_list:
            return pd.DataFrame()
        
        features_df = pd.DataFrame(features_list)
        return features_df


