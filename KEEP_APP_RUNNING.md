# KEEP STREAMLIT ALWAYS RUNNING - Setup Guide

## Option 1: Quick Start (Easiest) ⭐
Just double-click the file to run:
- **start_app.bat** (Windows Command Prompt)

This will automatically restart the app if it crashes.

---

## Option 2: Windows Task Scheduler (Runs on Startup)

1. Press `Win + R` and type: `taskschd.msc`
2. Click on "Create Task" in the right panel
3. Fill in:
   - Name: "Skin Disease Classifier"
   - Description: "Keep Streamlit app running"

4. Go to "Triggers" tab → Click "New"
   - Begin the task: "At log on"
   - Click OK

5. Go to "Actions" tab → Click "New"
   - Action: "Start a program"
   - Program/script: `C:\Users\Balkrishna\OneDrive\Desktop\Skin Disease Classifier\start_app.bat`
   - Click OK

6. Click "OK" to save

✅ App will now start automatically when you log in!

---

## Option 3: Run in Background (Advanced)

Use this PowerShell command to run in background:

```powershell
Start-Process -WindowStyle Minimized -FilePath "C:\Users\Balkrishna\anaconda3\python.exe" -ArgumentList "-m streamlit run app.py"
```

Or create a shortcut and edit its properties to run minimized.

---

## Option 4: Use PM2 (Node Service Manager)

Install Node Service Manager:
```
npm install -g pm2
```

Then run:
```
pm2 start "C:\Users\Balkrishna\anaconda3\python.exe" --name "skin-classifier" -- -m streamlit run app.py
pm2 startup windows
pm2 save
```

---

## ✅ Quick Access Methods

**Method 1:** Double-click `start_app.bat` from File Explorer

**Method 2:** Open PowerShell and run:
```powershell
cd "C:\Users\Balkrishna\OneDrive\Desktop\Skin Disease Classifier"
.\start_app.ps1
```

**Method 3:** Windows Terminal (recommended):
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
cd "C:\Users\Balkrishna\OneDrive\Desktop\Skin Disease Classifier"
.\start_app.ps1
```

---

## 📱 Access the App

Once running, open your browser and go to:
**http://localhost:8503**

---

## ❌ Stop the App

- Press `Ctrl + C` in the terminal/PowerShell window
- Or close the window

---

## 🔍 Check if App is Running

Open PowerShell and run:
```powershell
netstat -ano | findstr :8503
```

If you see a result, the app is running!

---

## 📋 Troubleshooting

**Issue:** "Python command not found"
**Fix:** Make sure you use the full path:
`C:\Users\Balkrishna\anaconda3\python.exe`

**Issue:** App crashes and doesn't restart
**Fix:** The batch/PS1 file will auto-restart. If not working, use Task Scheduler (Option 2)

**Issue:** Port 8503 already in use
**Fix:** Kill the process:
```powershell
Get-Process | Where-Object {$_.Name -like "*python*"} | Stop-Process -Force
```

---

## 🎯 Recommended Setup

1. Use **start_app.bat** (Double-click to run)
2. Keep the window open and minimized
3. Access app at http://localhost:8503
4. For auto-startup, use **Task Scheduler (Option 2)**
