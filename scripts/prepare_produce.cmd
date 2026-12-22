@echo off
cd /d D:\SmartFarm
set PYTHONIOENCODING=utf-8
.venv\Scripts\python -u -m training.prepare_images --only produce
echo PREP_DONE
