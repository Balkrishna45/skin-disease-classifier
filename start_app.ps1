# Skin Disease Classifier - Keep Streamlit Running
# PowerShell script to run and monitor the Streamlit app

Write-Host "========================================" -ForegroundColor Cyan
Write-Host " Skin Disease Classifier - Streamlit App" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

$pythonPath = "C:\Users\Balkrishna\anaconda3\python.exe"
$appDir = pwd

while ($true) {
    Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Starting Streamlit App..." -ForegroundColor Green
    
    & $pythonPath -m streamlit run app.py
    
    Write-Host ""
    Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] App stopped. Restarting in 5 seconds..." -ForegroundColor Yellow
    
    Start-Sleep -Seconds 5
}
