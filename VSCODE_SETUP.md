# Running Force Detection Model in Visual Studio Code

## Step 1: Open Project in VS Code

1. **Open VS Code**
2. **File → Open Folder** (or `Cmd+O` on Mac, `Ctrl+O` on Windows)
3. Navigate to: `~/force_detection_model`
4. Click **Open**

## Step 2: Set Up Python Environment

### Option A: Use System Python (Recommended for Quick Start)

1. **Open Terminal in VS Code**: 
   - `View → Terminal` (or `` Ctrl+` `` / `` Cmd+` ``)
   
2. **Check Python version**:
   ```bash
   python3 --version
   ```
   Should be Python 3.8 or higher

3. **Install dependencies**:
   ```bash
   pip3 install -r requirements.txt
   ```

### Option B: Use Virtual Environment (Recommended for Production)

1. **Create virtual environment**:
   ```bash
   python3 -m venv venv
   ```

2. **Activate virtual environment**:
   - **Mac/Linux**:
     ```bash
     source venv/bin/activate
     ```
   - **Windows**:
     ```bash
     venv\Scripts\activate
     ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Select Python Interpreter in VS Code**:
   - Press `Cmd+Shift+P` (Mac) or `Ctrl+Shift+P` (Windows)
   - Type: `Python: Select Interpreter`
   - Choose: `./venv/bin/python` (or `.\venv\Scripts\python.exe` on Windows)

## Step 3: Configure VS Code Settings

### Create `.vscode/settings.json` (Optional but Recommended)

Create a folder `.vscode` in the project root, then create `settings.json`:

```json
{
    "python.defaultInterpreterPath": "${workspaceFolder}/venv/bin/python",
    "python.terminal.activateEnvironment": true,
    "python.linting.enabled": true,
    "python.linting.pylintEnabled": false,
    "python.linting.flake8Enabled": true,
    "files.exclude": {
        "**/__pycache__": true,
        "**/*.pyc": true
    }
}
```

## Step 4: Run the Code

### Method 1: Using Integrated Terminal

1. **Open Terminal**: `View → Terminal` (or `` Ctrl+` ``)
2. **Run the script**:
   ```bash
   python main.py
   ```
   
   Or with options:
   ```bash
   python main.py --model_type comfort_binary
   python main.py --window_size 100 --sampling_rate 100.0
   ```

### Method 2: Using Run Button (Python Extension)

1. **Install Python Extension** (if not installed):
   - Open Extensions: `View → Extensions` (or `Cmd+Shift+X`)
   - Search: "Python"
   - Install: "Python" by Microsoft

2. **Open `main.py`**
3. **Click the "Run" button** (▶️) at the top right
   - Or press `F5` to debug
   - Or right-click in editor → "Run Python File in Terminal"

### Method 3: Create Launch Configuration (For Debugging)

1. **Create `.vscode/launch.json`**:
   ```json
   {
       "version": "0.2.0",
       "configurations": [
           {
               "name": "Python: Force Detection Model",
               "type": "python",
               "request": "launch",
               "program": "${workspaceFolder}/main.py",
               "console": "integratedTerminal",
               "args": [
                   "--model_type", "comfort_binary"
               ],
               "justMyCode": true
           },
           {
               "name": "Python: Force Detection Model (Regression)",
               "type": "python",
               "request": "launch",
               "program": "${workspaceFolder}/main.py",
               "console": "integratedTerminal",
               "args": [
                   "--model_type", "regression"
               ],
               "justMyCode": true
           }
       ]
   }
   ```

2. **Run with Debugger**:
   - Press `F5` or go to `Run → Start Debugging`
   - Select configuration from dropdown

## Step 5: Running Individual Modules

### Test Setup
```bash
python test_setup.py
```

### Run Specific Scripts
```bash
# Test data loading
python -c "from src.data_loader import DataLoader; print('OK')"

# Test preprocessing
python -c "from src.preprocessing import IMUPreprocessor; print('OK')"
```

## Step 6: Debugging

### Set Breakpoints
1. Click in the left margin next to line numbers (red dot appears)
2. Press `F5` to start debugging
3. Code will pause at breakpoints
4. Use debug panel to inspect variables

### Debug Controls
- **F5**: Continue/Start
- **F10**: Step Over
- **F11**: Step Into
- **Shift+F11**: Step Out
- **Shift+F5**: Stop

## Step 7: Viewing Results

### View Output Files
1. **Open File Explorer** in VS Code (left sidebar)
2. Navigate to `results/` folder
3. Click files to view:
   - `extracted_features.csv`
   - `comfort_thresholds.txt`
   - `force_detection_model.pkl` (or `comfort_classifier.pkl`)

### View CSV Files
- Right-click `extracted_features.csv` → "Open With..." → "Default Text Editor"
- Or install "Excel Viewer" extension for better CSV viewing

## Step 8: Jupyter Notebook (Optional)

If you want to use Jupyter notebooks:

1. **Install Jupyter Extension**:
   - Extensions → Search "Jupyter" → Install

2. **Create notebook**:
   - `File → New File → Jupyter Notebook`
   - Save as `analysis.ipynb`

3. **Example notebook cell**:
   ```python
   from src.data_loader import DataLoader
   from src.preprocessing import IMUPreprocessor
   from src.feature_extraction import FeatureExtractor
   import os
   
   # Load data
   loader = DataLoader(
       os.path.expanduser('~/Downloads/Actual Experimets 2'),
       os.path.expanduser('~/Downloads/Phone_10-24-2025')
   )
   imu_list, phone_list, poi_list = loader.load_all_data()
   print(f"Loaded {len(imu_list)} IMU datasets")
   ```

## Troubleshooting

### Issue: "Module not found"
**Solution**: 
- Make sure you're in the project directory
- Check Python interpreter is correct
- Reinstall dependencies: `pip install -r requirements.txt`

### Issue: "No such file or directory"
**Solution**:
- Check data paths in `main.py` or use command-line arguments:
  ```bash
  python main.py --imu_path ~/Downloads/Actual\ Experimets\ 2
  ```

### Issue: Terminal not showing output
**Solution**:
- Use integrated terminal: `View → Terminal`
- Or run in external terminal

### Issue: Python extension not working
**Solution**:
1. Install Python extension
2. Reload VS Code: `Cmd+Shift+P` → "Reload Window"
3. Select correct Python interpreter

## Quick Reference

### Keyboard Shortcuts
- `` Ctrl+` `` / `` Cmd+` ``: Toggle terminal
- `F5`: Run/Debug
- `Ctrl+Shift+P` / `Cmd+Shift+P`: Command palette
- `Ctrl+B` / `Cmd+B`: Toggle sidebar

### Useful Extensions
1. **Python** (Microsoft) - Required
2. **Python Docstring Generator** - For documentation
3. **Excel Viewer** - For CSV files
4. **Jupyter** - For notebooks (optional)

## Example: Complete Workflow

1. **Open VS Code**
2. **Open folder**: `~/force_detection_model`
3. **Open terminal**: `` Ctrl+` ``
4. **Install dependencies**: `pip install -r requirements.txt`
5. **Run**: `python main.py --model_type comfort_binary`
6. **View results**: Open `results/` folder in file explorer
7. **Debug if needed**: Set breakpoint, press `F5`

## Running with Different Options

```bash
# Binary classification
python main.py --model_type comfort_binary

# Regression
python main.py --model_type regression

# Custom window size
python main.py --window_size 200

# Custom output directory
python main.py --output_dir ./my_results

# All options
python main.py \
    --imu_path ~/Downloads/Actual\ Experimets\ 2 \
    --phone_path ~/Downloads/Phone_10-24-2025 \
    --output_dir ./results \
    --model_type comfort_binary \
    --window_size 100 \
    --sampling_rate 100.0
```

## Tips

1. **Use Integrated Terminal**: Keeps everything in one place
2. **Set Breakpoints**: Debug complex issues easily
3. **Use Command Palette**: `Cmd+Shift+P` for quick actions
4. **Split Terminal**: Right-click terminal tab → "Split Terminal"
5. **Watch Variables**: Add variables to watch panel while debugging

That's it! You're ready to run the code in VS Code! 🚀


