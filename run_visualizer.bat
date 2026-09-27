@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m streamlit run app\perturbation_explorer.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
) else (
  python -m streamlit run app\perturbation_explorer.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
)
if errorlevel 1 (
  echo.
  echo The visualizer dependencies may be missing.
  echo Install them once with: python -m pip install -e ".[visualizer]"
  pause
)
