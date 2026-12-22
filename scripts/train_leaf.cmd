@echo off
cd /d D:\SmartFarm
set PYTHONIOENCODING=utf-8
.venv\Scripts\python -u -m training.train_vision --data data/processed/plantvillage --name leaf_disease --epochs 8 --batch 32
echo TRAIN_DONE
