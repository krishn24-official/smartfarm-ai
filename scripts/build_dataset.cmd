@echo off
cd /d D:\SmartFarm
set PYTHONIOENCODING=utf-8
python -u -m training.build_crop_dataset
echo BUILD_DONE
