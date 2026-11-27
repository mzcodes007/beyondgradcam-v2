FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY core core
COPY configs configs
COPY data data
COPY features features
COPY models models
COPY train train
COPY xai xai
COPY trust trust
COPY biomarkers biomarkers
COPY eval eval
COPY api api
COPY docs docs
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
