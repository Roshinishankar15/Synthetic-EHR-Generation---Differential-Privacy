@echo off
cd /d "%~dp0"
python -m streamlit run src\streamlit_app.py
pause
