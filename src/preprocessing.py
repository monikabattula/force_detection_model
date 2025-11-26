"""
Preprocessing Pipeline for IMU Data
Handles filtering, resampling, synchronization, and data cleaning
"""

import pandas as pd
import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d
from typing import Dict, Tuple, Optional


class IMUPreprocessor:
    """Preprocesses IMU data for feature extraction"""
    
    def __init__(self, 
                 sampling_rate: float = 100.0,
                 lowpass_cutoff: float = 20.0,
                 highpass_cutoff: float = 0.5):
        """
        Initialize preprocessor
        
        Args:
            sampling_rate: Target sampling rate in Hz
            lowpass_cutoff: Lowpass filter cutoff frequency (Hz)
            highpass_cutoff: Highpass filter cutoff frequency (Hz)
        """
        self.sampling_rate = sampling_rate
        self.lowpass_cutoff = lowpass_cutoff
        self.highpass_cutoff = highpass_cutoff
        
    def remove_outliers(self, data: np.ndarray, z_threshold: float = 3.0) -> np.ndarray:
        """
        Remove outliers using Z-score method
        
        Args:
            data: Input data array
            z_threshold: Z-score threshold for outlier detection
            
        Returns:
            Data with outliers replaced by median
        """
        if len(data) == 0:
            return data
            
        z_scores = np.abs((data - np.median(data)) / (np.std(data) + 1e-10))
        outliers = z_scores > z_threshold
        
        if np.any(outliers):
            median_val = np.median(data[~outliers])
            data_cleaned = data.copy()
            data_cleaned[outliers] = median_val
            return data_cleaned
        
        return data
    
    def apply_lowpass_filter(self, data: np.ndarray, cutoff: float, 
                            sampling_rate: float) -> np.ndarray:
        """
        Apply lowpass Butterworth filter
        
        Args:
            data: Input data
            cutoff: Cutoff frequency (Hz)
            sampling_rate: Sampling rate (Hz)
            
        Returns:
            Filtered data
        """
        if len(data) < 4:
            return data
            
        nyquist = sampling_rate / 2.0
        normal_cutoff = cutoff / nyquist
        
        try:
            b, a = signal.butter(4, normal_cutoff, btype='low', analog=False)
            filtered_data = signal.filtfilt(b, a, data)
            return filtered_data
        except:
            return data
    
    def apply_highpass_filter(self, data: np.ndarray, cutoff: float,
                             sampling_rate: float) -> np.ndarray:
        """
        Apply highpass Butterworth filter
        
        Args:
            data: Input data
            cutoff: Cutoff frequency (Hz)
            sampling_rate: Sampling rate (Hz)
            
        Returns:
            Filtered data
        """
        if len(data) < 4:
            return data
            
        nyquist = sampling_rate / 2.0
        normal_cutoff = cutoff / nyquist
        
        try:
            b, a = signal.butter(4, normal_cutoff, btype='high', analog=False)
            filtered_data = signal.filtfilt(b, a, data)
            return filtered_data
        except:
            return data
    
    def resample_data(self, data: pd.DataFrame, target_rate: float) -> pd.DataFrame:
        """
        Resample data to target sampling rate
        
        Args:
            data: DataFrame with timestamp_s and x, y, z columns
            target_rate: Target sampling rate (Hz)
            
        Returns:
            Resampled DataFrame
        """
        if data.empty or 'timestamp_s' not in data.columns:
            return data
        
        data = data.copy()
        
        # Ensure timestamp_s is numeric
        data['timestamp_s'] = pd.to_numeric(data['timestamp_s'], errors='coerce')
        data = data.dropna(subset=['timestamp_s'])
        
        if data.empty:
            return data
        
        # Get time range
        min_time = data['timestamp_s'].min()
        max_time = data['timestamp_s'].max()
        
        # Create new time array at target rate
        target_period = 1.0 / target_rate
        new_times = np.arange(min_time, max_time + target_period, target_period)
        
        if len(new_times) == 0:
            return data
        
        # Create new dataframe with interpolated values
        resampled_data = {'timestamp_s': new_times}
        
        # Interpolate each numeric column
        for col in data.columns:
            if col != 'timestamp_s':
                # Check if column is numeric
                if pd.api.types.is_numeric_dtype(data[col]):
                    try:
                        # Use linear interpolation
                        resampled_data[col] = np.interp(
                            new_times,
                            data['timestamp_s'].values,
                            pd.to_numeric(data[col], errors='coerce').values
                        )
                    except:
                        # If interpolation fails, use forward fill
                        col_data = pd.to_numeric(data[col], errors='coerce')
                        col_data = col_data.ffill()
                        resampled_data[col] = np.interp(
                            new_times,
                            data['timestamp_s'].values,
                            col_data.values
                        )
                else:
                    # For non-numeric columns, use nearest neighbor
                    # Find closest original timestamp for each new timestamp
                    closest_indices = np.searchsorted(data['timestamp_s'].values, new_times, side='left')
                    closest_indices = np.clip(closest_indices, 0, len(data) - 1)
                    resampled_data[col] = data[col].iloc[closest_indices].values
        
        resampled = pd.DataFrame(resampled_data)
        
        return resampled
    
    def calculate_magnitude(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """
        Calculate magnitude vector
        
        Args:
            x, y, z: Component arrays
            
        Returns:
            Magnitude array
        """
        return np.sqrt(x**2 + y**2 + z**2)
    
    def remove_gravity(self, acc_data: pd.DataFrame) -> pd.DataFrame:
        """
        Remove gravity component from accelerometer data using highpass filter
        
        Args:
            acc_data: Accelerometer DataFrame with x, y, z columns
            
        Returns:
            DataFrame with gravity-removed acceleration
        """
        if acc_data.empty:
            return acc_data
        
        acc_data = acc_data.copy()
        
        # Estimate gravity as mean (assuming device is mostly stationary initially)
        # Or use highpass filter to remove DC component
        for axis in ['x', 'y', 'z']:
            if axis in acc_data.columns:
                # Use highpass filter to remove gravity (DC component)
                acc_data[axis] = self.apply_highpass_filter(
                    acc_data[axis].values,
                    self.highpass_cutoff,
                    self.sampling_rate
                )
        
        return acc_data
    
    def preprocess_imu_data(self, imu_data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """
        Complete preprocessing pipeline for IMU data
        
        Args:
            imu_data: Dictionary with 'ACC', 'GYR', 'MAG' DataFrames
            
        Returns:
            Preprocessed IMU data dictionary
        """
        processed_data = {}
        
        for sensor_type, sensor_df in imu_data.items():
            if sensor_type in ['ACC', 'GYR', 'MAG'] and not sensor_df.empty:
                df = sensor_df.copy()
                
                # Remove outliers from each axis
                for axis in ['x', 'y', 'z']:
                    if axis in df.columns:
                        df[axis] = self.remove_outliers(df[axis].values)
                
                # Resample to target rate
                if 'timestamp_s' in df.columns:
                    df = self.resample_data(df, self.sampling_rate)
                
                # Apply lowpass filter to remove high-frequency noise
                for axis in ['x', 'y', 'z']:
                    if axis in df.columns:
                        df[axis] = self.apply_lowpass_filter(
                            df[axis].values,
                            self.lowpass_cutoff,
                            self.sampling_rate
                        )
                
                # Remove gravity from accelerometer
                if sensor_type == 'ACC':
                    df = self.remove_gravity(df)
                
                # Calculate magnitude
                if all(col in df.columns for col in ['x', 'y', 'z']):
                    df['magnitude'] = self.calculate_magnitude(
                        df['x'].values,
                        df['y'].values,
                        df['z'].values
                    )
                
                processed_data[sensor_type] = df
        
        return processed_data
    
    def synchronize_with_phone_data(self, 
                                   imu_data: Dict[str, pd.DataFrame],
                                   phone_data: pd.DataFrame,
                                   time_tolerance: float = 0.1) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
        """
        Synchronize IMU data with phone data based on timestamps
        
        Args:
            imu_data: Preprocessed IMU data
            phone_data: Phone sensor data with Time column
            time_tolerance: Time tolerance for synchronization (seconds)
            
        Returns:
            Tuple of (synchronized_imu_data, synchronized_phone_data)
        """
        if phone_data.empty or 'Time' not in phone_data.columns:
            return imu_data, phone_data
        
        # Normalize IMU timestamps to start from 0 (like phone data)
        # This handles the case where IMU has absolute timestamps and phone has relative
        synchronized_imu = {}
        imu_min_time = None
        
        # Find minimum IMU time across all sensors
        for sensor_type, sensor_df in imu_data.items():
            if not sensor_df.empty and 'timestamp_s' in sensor_df.columns:
                imu_times = sensor_df['timestamp_s'].values
                if imu_min_time is None or imu_times.min() < imu_min_time:
                    imu_min_time = imu_times.min()
        
        if imu_min_time is None:
            return imu_data, phone_data
        
        # Normalize IMU timestamps
        for sensor_type, sensor_df in imu_data.items():
            if not sensor_df.empty and 'timestamp_s' in sensor_df.columns:
                df = sensor_df.copy()
                # Normalize to start from 0
                df['timestamp_s'] = df['timestamp_s'] - imu_min_time
                synchronized_imu[sensor_type] = df
        
        # Find common time range (now both should start near 0)
        phone_times = phone_data['Time'].values
        
        # Get time ranges
        imu_times_all = []
        for sensor_df in synchronized_imu.values():
            if not sensor_df.empty and 'timestamp_s' in sensor_df.columns:
                imu_times_all.extend(sensor_df['timestamp_s'].values)
        
        if not imu_times_all:
            return imu_data, phone_data
        
        imu_min = min(imu_times_all)
        imu_max = max(imu_times_all)
        phone_min = phone_times.min()
        phone_max = phone_times.max()
        
        # Find overlapping time range
        min_time = max(imu_min, phone_min)
        max_time = min(imu_max, phone_max)
        
        # If no overlap, try to align by assuming they start at similar times
        if min_time > max_time or max_time - min_time < 1.0:
            # No clear overlap, use the shorter duration
            duration = min(imu_max - imu_min, phone_max - phone_min)
            min_time = 0
            max_time = duration
        
        # Filter both datasets to common time range
        final_imu = {}
        for sensor_type, sensor_df in synchronized_imu.items():
            if not sensor_df.empty and 'timestamp_s' in sensor_df.columns:
                imu_times = sensor_df['timestamp_s'].values
                imu_mask = (imu_times >= min_time) & (imu_times <= max_time)
                final_imu[sensor_type] = sensor_df[imu_mask].copy()
        
        phone_mask = (phone_times >= min_time) & (phone_times <= max_time)
        synchronized_phone = phone_data[phone_mask].copy()
        
        return final_imu, synchronized_phone

