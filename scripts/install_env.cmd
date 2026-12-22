@echo off
cd /d D:\SmartFarm
set PIP_CACHE_DIR=D:\SmartFarm\.pipcache
set TMP=D:\SmartFarm\.tmp
set TEMP=D:\SmartFarm\.tmp
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install timm scikit-learn xgboost pandas pyarrow streamlit requests joblib pillow matplotlib huggingface_hub
.venv\Scripts\python -c "import torch;print('TORCH', torch.__version__, 'CUDA', torch.cuda.is_available())"
echo INSTALL_DONE
