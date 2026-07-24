@echo off
REM Start Skin Disease Classifier - Streamlit App
REM This script keeps the app running and restarts if it crashes

echo ========================================
echo  Skin Disease Classifier - Starting App
echo ========================================
echo.

:loop
echo [%date% %time%] Starting Streamlit App...
C:\Users\Balkrishna\anaconda3\python.exe -m streamlit run app.py

echo.
echo [%date% %time%] App stopped. Restarting in 5 seconds...
timeout /t 5

goto loop
