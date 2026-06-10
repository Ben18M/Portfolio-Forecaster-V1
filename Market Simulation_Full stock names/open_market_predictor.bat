@echo off
setlocal

cd /d "%~dp0"

set "PREDICTOR_URL=http://localhost:8503"
set "PREDICTOR_APP=portfolio_forecaster/app_names.py"
set "VENV_DIR=%~dp0.venv"
set "PYTHON_EXE=%VENV_DIR%\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    where python >nul 2>nul
    if errorlevel 1 (
        echo Python was not found on PATH.
        echo Install Python 3.12 or add it to PATH, then run this file again.
        pause
        exit /b 1
    )

    echo Creating the private Python environment...
    python -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo The private Python environment could not be created.
        pause
        exit /b 1
    )
)

"%PYTHON_EXE%" -c "import pandas, numpy, yfinance, plotly, streamlit" >nul 2>nul
if errorlevel 1 (
    echo Installing the required Python packages...
    "%PYTHON_EXE%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo The required Python packages could not be installed.
        echo Check the internet connection and try again.
        pause
        exit /b 1
    )
)

echo Opening the Full Stock Name Market Predictor...
echo Search with ordinary names such as Apple, Amazon, or Vanguard S&P 500 ETF.
echo Using the private Python environment at:
echo %PYTHON_EXE%
echo.

for /f "tokens=5" %%P in ('netstat -ano ^| findstr /C:"0.0.0.0:8503" /C:"[::]:8503"') do (
    taskkill /PID %%P /F >nul 2>nul
)

echo Starting the predictor server...
echo.
echo A PowerShell window will stay open while the predictor is running.
echo Close that window, or press Ctrl+C inside it, to stop the predictor.
echo.

start "Full Stock Name Market Predictor" powershell -NoExit -ExecutionPolicy Bypass -Command "$Host.UI.RawUI.WindowTitle = 'Full Stock Name Market Predictor'; Set-Location -LiteralPath '%~dp0'; & '%PYTHON_EXE%' -m streamlit run '%PREDICTOR_APP%' --server.address 127.0.0.1 --server.port 8503 --server.headless true --browser.gatherUsageStats false --server.fileWatcherType none"

echo Waiting for the predictor to start...
timeout /t 7 >nul
start "" "%PREDICTOR_URL%"

endlocal
