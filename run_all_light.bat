@echo off
cd /d "%~dp0"
python run_experiments.py
python make_figures.py
python run_extra.py light
pause
