# SmartFarm on Hugging Face Spaces (free CPU tier). Local: docker build -t smartfarm . && docker run -p 7860:7860 smartfarm
FROM python:3.13-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image small; inference takes ~50 ms per image on CPU
COPY --chown=user requirements-space.txt .
RUN pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-space.txt

COPY --chown=user . .

EXPOSE 7860
# XSRF protection breaks file uploads inside the Spaces iframe
CMD ["streamlit", "run", "app/main.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.enableXsrfProtection=false", "--server.enableCORS=false", "--browser.gatherUsageStats=false"]
