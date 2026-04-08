FROM python:3.13-slim

WORKDIR /app

# System deps for scipy/numpy compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Install Python deps first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all source code
COPY . .

# Model checkpoints are baked into image (or use K8s volume mount)
# Verify checkpoints exist:
RUN python -c "from pathlib import Path; \
    assert Path('models_training/outputs/checkpoints/best_model_rhythm.pth').exists() or \
           list(Path('models_training/outputs/checkpoints').glob('*.pth')), \
    'No model checkpoints found in models_training/outputs/checkpoints/'"

# Entry point
CMD ["python", "kafka_consumer.py"]
