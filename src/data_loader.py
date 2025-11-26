"""
Data Loading Module
Handles loading IMU data and Phone sensor data from CSV files
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional


class DataLoader:
    """Loads and organizes IMU and Phone sensor data"""
    
    def __init__(self, imu_data_path: str, phone_data_path: str):
        """
        Initialize data loader
        
        Args:
            imu_data_path: Path to directory containing IMU CSV files
            phone_data_path: Path to directory containing Phone CSV files
        """
        self.imu_data_path = Path(imu_data_path)
        self.phone_data_path = Path(phone_data_path)
        self.imu_files = []
        self.phone_timeseries_files = []
        self.phone_poi_files = []
        
    def discover_files(self):
        """Discover all CSV files in the data directories"""
        # Find IMU files
        if self.imu_data_path.exists():
            for root, dirs, files in os.walk(self.imu_data_path):
                for file in files:
                    if file.endswith('_imu.csv'):
                        self.imu_files.append(Path(root) / file)
        
        # Find Phone files
        if self.phone_data_path.exists():
            for file in os.listdir(self.phone_data_path):
                if file.endswith('.csv'):
                    full_path = self.phone_data_path / file
                    if 'timeseries' in file:
                        self.phone_timeseries_files.append(full_path)
                    elif 'poiData' in file:
                        self.phone_poi_files.append(full_path)
        
        print(f"Found {len(self.imu_files)} IMU files")
        print(f"Found {len(self.phone_timeseries_files)} Phone timeseries files")
        print(f"Found {len(self.phone_poi_files)} Phone POI files")
        
    def load_imu_file(self, file_path: Path) -> Dict[str, pd.DataFrame]:
        """
        Load a single IMU CSV file and separate by sensor type
        
        Args:
            file_path: Path to IMU CSV file
            
        Returns:
            Dictionary with keys 'ACC', 'GYR', 'MAG' containing DataFrames
        """
        try:
            df = pd.read_csv(file_path)
            
            # Separate by sensor type
            data = {}
            for sensor_type in ['ACC', 'GYR', 'MAG']:
                sensor_data = df[df['type'] == sensor_type].copy()
                if not sensor_data.empty:
                    # Convert timestamp to seconds
                    sensor_data['timestamp_s'] = sensor_data['timestamp_ms'] / 1000.0
                    sensor_data = sensor_data.sort_values('timestamp_s')
                    sensor_data.reset_index(drop=True, inplace=True)
                data[sensor_type] = sensor_data
            
            return data
            
        except Exception as e:
            print(f"Error loading IMU file {file_path}: {e}")
            return {'ACC': pd.DataFrame(), 'GYR': pd.DataFrame(), 'MAG': pd.DataFrame()}
    
    def load_phone_timeseries(self, file_path: Path) -> pd.DataFrame:
        """
        Load phone timeseries data
        
        Args:
            file_path: Path to phone timeseries CSV file
            
        Returns:
            DataFrame with phone sensor data
        """
        try:
            df = pd.read_csv(file_path)
            # Replace -nan(ind) and nan values
            df = df.replace('-nan(ind)', np.nan)
            df = df.replace('nan', np.nan)
            
            # Convert numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            return df
            
        except Exception as e:
            print(f"Error loading phone timeseries file {file_path}: {e}")
            return pd.DataFrame()
    
    def load_phone_poi(self, file_path: Path) -> pd.DataFrame:
        """
        Load phone POI (Point of Interest) data
        
        Args:
            file_path: Path to phone POI CSV file
            
        Returns:
            DataFrame with POI data
        """
        try:
            df = pd.read_csv(file_path)
            # Replace -nan(ind) and nan values
            df = df.replace('-nan(ind)', np.nan)
            df = df.replace('nan', np.nan)
            
            # Convert numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            return df
            
        except Exception as e:
            print(f"Error loading phone POI file {file_path}: {e}")
            return pd.DataFrame()
    
    def load_all_data(self) -> Tuple[List[Dict], List[pd.DataFrame], List[pd.DataFrame]]:
        """
        Load all data files
        
        Returns:
            Tuple of (imu_data_list, phone_timeseries_list, phone_poi_list)
        """
        self.discover_files()
        
        imu_data_list = []
        phone_timeseries_list = []
        phone_poi_list = []
        
        # Load IMU data
        for imu_file in self.imu_files:
            imu_data = self.load_imu_file(imu_file)
            if any(not df.empty for df in imu_data.values()):
                imu_data['file_path'] = str(imu_file)
                imu_data_list.append(imu_data)
        
        # Load Phone timeseries data
        for phone_file in self.phone_timeseries_files:
            phone_data = self.load_phone_timeseries(phone_file)
            if not phone_data.empty:
                phone_data['file_path'] = str(phone_file)
                phone_timeseries_list.append(phone_data)
        
        # Load Phone POI data
        for poi_file in self.phone_poi_files:
            poi_data = self.load_phone_poi(poi_file)
            if not poi_data.empty:
                poi_data['file_path'] = str(poi_file)
                phone_poi_list.append(poi_data)
        
        return imu_data_list, phone_timeseries_list, phone_poi_list

