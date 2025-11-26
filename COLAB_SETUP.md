# Running Force Detection Model in Google Colab

## Quick Start Guide

### Step 1: Open Colab Notebook

1. **Upload the notebook**:
   - Go to [Google Colab](https://colab.research.google.com/)
   - Click **File → Upload notebook**
   - Upload: `Force_Detection_Model_Colab.ipynb`

2. **Or create new notebook**:
   - Go to [Google Colab](https://colab.research.google.com/)
   - Click **File → New notebook**
   - Copy code from cells below

### Step 2: Upload Data Files

**Method 1: Direct Upload (Recommended for small files)**

1. Click the **folder icon** (📁) in the left sidebar
2. Click **"Upload"** button
3. Upload your data folders:
   - `Actual Experimets 2` folder (with IMU CSV files)
   - `Phone_10-24-2025` folder (with Phone CSV files)

**Method 2: Google Drive (Recommended for large files)**

1. Upload your data to Google Drive
2. In Colab, run:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
3. Update paths in code:
   ```python
   IMU_PATH = '/content/drive/MyDrive/Actual Experimets 2'
   PHONE_PATH = '/content/drive/MyDrive/Phone_10-24-2025'
   ```

### Step 3: Upload Source Code

**Option A: Upload Files Manually**

1. Click folder icon (📁) in left sidebar
2. Create folder: `force_detection_model/src`
3. Upload these files:
   - `src/data_loader.py`
   - `src/preprocessing.py`
   - `src/feature_extraction.py`
   - `src/model.py`
   - `src/comfort_threshold.py`
   - `src/comfort_classifier.py`
   - `src/__init__.py`

**Option B: Create Files in Colab**

Run this cell to create all source files:

```python
# This will create all source files in Colab
# (See detailed code in next section)
```

**Option C: Clone from GitHub**

If you push code to GitHub:
```python
!git clone https://github.com/yourusername/force_detection_model.git
```

### Step 4: Install Dependencies

Run this cell:
```python
!pip install numpy pandas scikit-learn scipy matplotlib seaborn joblib tqdm -q
```

### Step 5: Run the Model

Run the main execution cell. It will:
1. Load data
2. Preprocess IMU data
3. Extract features
4. Train model
5. Determine thresholds
6. Save results

### Step 6: Download Results

Results are saved in `/content/force_detection_model/results/`

To download:
```python
from google.colab import files
import zipfile
import os

# Create zip
results_dir = '/content/force_detection_model/results'
zip_path = '/content/results.zip'

with zipfile.ZipFile(zip_path, 'w') as zipf:
    for root, dirs, files_list in os.walk(results_dir):
        for file in files_list:
            file_path = os.path.join(root, file)
            zipf.write(file_path, os.path.relpath(file_path, results_dir))

# Download
files.download(zip_path)
```

## Complete Colab Notebook Structure

### Cell 1: Install Dependencies
```python
!pip install numpy pandas scikit-learn scipy matplotlib seaborn joblib tqdm -q
```

### Cell 2: Mount Google Drive (Optional)
```python
from google.colab import drive
drive.mount('/content/drive')
```

### Cell 3: Create Project Structure
```python
import os
os.makedirs('force_detection_model/src', exist_ok=True)
os.makedirs('force_detection_model/results', exist_ok=True)
```

### Cell 4: Upload Source Files

**Option 1: Upload via file browser** (easiest)
- Use left sidebar to upload files

**Option 2: Create files programmatically** (see next section)

### Cell 5: Set Paths
```python
# Update these paths based on where you uploaded data
IMU_PATH = '/content/Actual Experimets 2'  # or '/content/drive/MyDrive/...'
PHONE_PATH = '/content/Phone_10-24-2025'    # or '/content/drive/MyDrive/...'
OUTPUT_DIR = '/content/force_detection_model/results'
```

### Cell 6: Import and Run
```python
import sys
sys.path.insert(0, '/content/force_detection_model')

from src.data_loader import DataLoader
from src.preprocessing import IMUPreprocessor
from src.feature_extraction import FeatureExtractor
from src.comfort_classifier import ComfortClassifier
# ... (rest of the code)
```

## Creating Source Files in Colab

If you want to create source files directly in Colab, you can use this approach:

```python
# Create data_loader.py
data_loader_code = """
# Paste contents of src/data_loader.py here
"""

with open('/content/force_detection_model/src/data_loader.py', 'w') as f:
    f.write(data_loader_code)

# Repeat for other files...
```

**Better approach**: Upload files via file browser or use GitHub.

## Path Differences: Local vs Colab

| Local Path | Colab Path |
|------------|------------|
| `~/Downloads/Actual Experimets 2` | `/content/Actual Experimets 2` |
| `~/Downloads/Phone_10-24-2025` | `/content/Phone_10-24-2025` |
| `./results` | `/content/force_detection_model/results` |

## Tips for Colab

1. **Use GPU/TPU** (if needed):
   - Runtime → Change runtime type → GPU/TPU
   - Free tier includes limited GPU access

2. **Save notebook to Drive**:
   - File → Save a copy in Drive

3. **Download results**:
   - Use `files.download()` for individual files
   - Use zip for multiple files

4. **Large files**:
   - Use Google Drive instead of direct upload
   - Drive has more storage space

5. **Session timeout**:
   - Colab sessions timeout after inactivity
   - Save important results to Drive

## Troubleshooting

### Issue: "Module not found"
**Solution**: 
- Make sure you uploaded all source files
- Check paths in `sys.path.insert()`
- Restart runtime: Runtime → Restart runtime

### Issue: "File not found"
**Solution**:
- Check file paths are correct
- Use `!ls` to list files in directory
- Update paths in code

### Issue: "Out of memory"
**Solution**:
- Use smaller window size: `window_size=50`
- Process fewer files at once
- Clear variables: `del variable_name`

### Issue: "Session crashed"
**Solution**:
- Colab has resource limits
- Try processing smaller batches
- Use Google Drive for large files

## Example: Complete Workflow

1. **Open Colab**: Go to colab.research.google.com
2. **Upload notebook**: `Force_Detection_Model_Colab.ipynb`
3. **Upload data**: Use file browser to upload data folders
4. **Upload code**: Upload `src/` folder with all Python files
5. **Run cells**: Execute cells in order
6. **Download results**: Use download cell at the end

## Advantages of Colab

✅ **Free GPU/TPU access** (limited)  
✅ **No local installation needed**  
✅ **Easy sharing** (share notebook link)  
✅ **Cloud storage** (Google Drive integration)  
✅ **Pre-installed packages** (most ML libraries)  

## Limitations

⚠️ **Session timeout** (after inactivity)  
⚠️ **Resource limits** (memory, compute)  
⚠️ **File size limits** (for direct upload)  
⚠️ **Internet required**  

## Quick Reference

```python
# Install packages
!pip install package_name

# List files
!ls /content

# Check Python version
!python --version

# Mount Drive
from google.colab import drive
drive.mount('/content/drive')

# Download file
from google.colab import files
files.download('/path/to/file')

# Change directory
import os
os.chdir('/content/force_detection_model')
```

That's it! You're ready to run the model in Google Colab! 🚀


