@echo off
echo ========================================
echo Signal Optimization via CoLight
echo ========================================
echo.

echo Activating virtual environment...
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
    echo Virtual environment activated successfully.
) else (
    echo ERROR: Virtual environment not found!
    echo Please run: python setup.py
    pause
    exit /b 1
)

echo.
echo Checking GPU availability...
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'GPU Count: {torch.cuda.device_count()}'); print(f'GPU Name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

echo.
echo Starting Streamlit application...
echo Application will open in your default browser...
echo.

streamlit run app.py

echo.
echo Application stopped. Press any key to exit...
pause
