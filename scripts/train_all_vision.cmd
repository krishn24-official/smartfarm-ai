@echo off
cd /d D:\SmartFarm
set PYTHONIOENCODING=utf-8
:waitprep
findstr /c:"PREP_DONE" reports\prepare_produce.log >nul 2>&1
if errorlevel 1 (timeout /t 30 /nobreak >nul & goto waitprep)
.venv\Scripts\python -u -m training.train_vision --data data/processed/plantvillage --name leaf_disease --epochs 8 --batch 32 --workers 2 > reports\train_leaf.log 2>&1
echo TRAIN_DONE>> reports\train_leaf.log
.venv\Scripts\python -u -m training.train_vision --data data/processed/produce --name produce --epochs 12 --batch 32 --workers 2 > reports\train_produce.log 2>&1
echo TRAIN_DONE>> reports\train_produce.log
