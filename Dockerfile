# Azure GPU optimized Dockerfile
FROM nvidia/cuda:11.8-devel-ubuntu20.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV TORCH_CUDA_ARCH_LIST="6.0 6.1 7.0 7.5 8.0 8.6+PTX"

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    git \
    wget \
    curl \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements and install Python dependencies
COPY requirements-azure.txt .
RUN pip3 install --no-cache-dir -r requirements-azure.txt

# Install PyTorch with CUDA support
RUN pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p uploads outputs data/processed/rectified_crops/{floor,wall,ceiling} \
    data/input/photo_assignments trained_models/texture_gen/v2/checkpoints \
    trained_models/texture_prop/v2/checkpoints conf/plan2scene/texture_prop_conf \
    conf/plan2scene/texture_synth_conf

# Set Python path
ENV PYTHONPATH="/app/plan2scene/code/src:$PYTHONPATH"

# Expose port
EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8080/test || exit 1

# Run the application
CMD ["python3", "app.py"]