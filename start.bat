@echo off
echo ============================================================
echo Smart Price Tracker - Quick Start
echo ============================================================
echo.

REM Check if models exist
if not exist "models\xgb_pipeline.pkl" (
    echo [!] Models not found. Training models first...
    echo.
    python run_training.py
    if errorlevel 1 (
        echo.
        echo [X] Training failed. Please check the error messages above.
        pause
        exit /b 1
    )
    echo.
    echo [+] Training completed successfully!
    echo.
)

echo [+] Starting Streamlit application...
echo.
echo The app will open in your browser at http://localhost:8501
echo Press Ctrl+C to stop the server
echo.
streamlit run app.py

pause
