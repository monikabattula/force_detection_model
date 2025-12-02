#!/bin/bash

# Command to run model training and get actual output
# This will train the models and show real training metrics

cd /Users/battulamonika/force_detection_model

echo "==================================================================="
echo "Running Model Training..."
echo "==================================================================="
echo ""

# Run the actual model training
python3 main.py --model_type comfort_binary

echo ""
echo "==================================================================="
echo "Training Complete!"
echo "==================================================================="

