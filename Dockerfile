# Production Dockerfile for SatQ AI FastAPI Backend
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for OpenCV and Rasterio
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install python packages
COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend application source code
COPY backend /app

# Ensure weights directory exists and train baseline weights if not present
RUN python -c "from app.ml.train import train; train(epochs=1, num_samples=10)" || true

# Expose FastAPI backend port
EXPOSE 8000

# Run FastAPI production server with Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
