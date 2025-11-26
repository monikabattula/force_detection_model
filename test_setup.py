"""
Quick test script to verify setup
"""

import sys
from pathlib import Path

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing imports...")
    try:
        import numpy
        print("  ✓ numpy")
    except ImportError:
        print("  ✗ numpy - Run: pip install numpy")
        return False
    
    try:
        import pandas
        print("  ✓ pandas")
    except ImportError:
        print("  ✗ pandas - Run: pip install pandas")
        return False
    
    try:
        import sklearn
        print("  ✓ scikit-learn")
    except ImportError:
        print("  ✗ scikit-learn - Run: pip install scikit-learn")
        return False
    
    try:
        import scipy
        print("  ✓ scipy")
    except ImportError:
        print("  ✗ scipy - Run: pip install scipy")
        return False
    
    return True

def test_modules():
    """Test if project modules can be imported"""
    print("\nTesting project modules...")
    try:
        from src.data_loader import DataLoader
        print("  ✓ data_loader")
    except Exception as e:
        print(f"  ✗ data_loader: {e}")
        return False
    
    try:
        from src.preprocessing import IMUPreprocessor
        print("  ✓ preprocessing")
    except Exception as e:
        print(f"  ✗ preprocessing: {e}")
        return False
    
    try:
        from src.feature_extraction import FeatureExtractor
        print("  ✓ feature_extraction")
    except Exception as e:
        print(f"  ✗ feature_extraction: {e}")
        return False
    
    try:
        from src.model import ForceDetectionModel
        print("  ✓ model")
    except Exception as e:
        print(f"  ✗ model: {e}")
        return False
    
    try:
        from src.comfort_threshold import ComfortThresholdDeterminer
        print("  ✓ comfort_threshold")
    except Exception as e:
        print(f"  ✗ comfort_threshold: {e}")
        return False
    
    return True

def test_data_paths():
    """Test if data paths exist"""
    print("\nTesting data paths...")
    from pathlib import Path
    
    imu_path = Path.home() / "Downloads" / "Actual Experimets 2"
    phone_path = Path.home() / "Downloads" / "Phone_10-24-2025"
    
    if imu_path.exists():
        csv_files = list(imu_path.rglob("*.csv"))
        print(f"  ✓ IMU path exists ({len(csv_files)} CSV files found)")
    else:
        print(f"  ✗ IMU path not found: {imu_path}")
        print("    Update path in main.py or use --imu_path argument")
    
    if phone_path.exists():
        csv_files = list(phone_path.rglob("*.csv"))
        print(f"  ✓ Phone path exists ({len(csv_files)} CSV files found)")
    else:
        print(f"  ✗ Phone path not found: {phone_path}")
        print("    Update path in main.py or use --phone_path argument")
    
    return True

if __name__ == '__main__':
    print("=" * 60)
    print("FORCE DETECTION MODEL - SETUP TEST")
    print("=" * 60)
    print()
    
    all_ok = True
    
    if not test_imports():
        all_ok = False
        print("\n⚠ Install missing packages: pip install -r requirements.txt")
    
    if not test_modules():
        all_ok = False
    
    test_data_paths()
    
    print()
    print("=" * 60)
    if all_ok:
        print("✓ Setup looks good! You can run: python main.py")
    else:
        print("⚠ Some issues found. Please fix them before running main.py")
    print("=" * 60)


