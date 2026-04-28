#!/bin/bash

echo "============================================================"
echo "Smart Price Tracker - Quick Start"
echo "============================================================"
echo ""

# Check if models exist
if [ ! -f "models/xgb_pipeline.pkl" ]; then
    echo "[!] Models not found. Training models first..."
    echo ""
    python run_training.py
    if [ $? -ne 0 ]; then
        echo ""
        echo "[X] Training failed. Please check the error messages above."
        exit 1
    fi
    echo ""
    echo "[+] Training completed successfully!"
    echo ""
fi

echo "[+] Starting Streamlit application..."
echo ""
echo "The app will open in your browser at http://localhost:8501"
echo "Press Ctrl+C to stop the server"
echo ""
streamlit run app.py
