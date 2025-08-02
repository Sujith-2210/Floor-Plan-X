# Plan2Scene Web Application

A web interface for the Plan2Scene 3D scene generation system that processes architectural floorplans and generates textured 3D scenes.

## Prerequisites

- Python 3.8 or higher
- macOS (optimized for Apple Silicon M1/M2/M3/M4)
- At least 8GB RAM (16GB recommended)
- 5GB free disk space for models and data

## Quick Setup

### Option 1: Automated Setup (Recommended)
```bash
# Make setup script executable and run it
chmod +x setup_venv.sh
./setup_venv.sh
```

### Option 2: Manual Setup
Follow the detailed instructions in `SETUP_INSTRUCTIONS.md`

### Option 3: Step-by-step
```bash
# 1. Create virtual environment
python3 -m venv plan2scene_env

# 2. Activate environment
source plan2scene_env/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric
pip install -r requirements.txt

# 4. Set environment variables
export PYTHONPATH="./plan2scene/code/src:$PYTHONPATH"
```

## Daily Usage

### Start the application:
```bash
# Activate environment (use the convenient script)
source activate_env.sh

# Run the application
python app.py
```

### Stop working:
```bash
# Deactivate environment
source deactivate_env.sh
```

## Verify Installation

Check if everything is set up correctly:
```bash
python check_requirements.py
```

## Access the Application

1. Start the app: `python app.py`
2. Open your browser to: http://localhost:5000
3. Upload your files and process scenes!

## File Requirements

Upload these files through the web interface:
- **scene.json**: Floorplan structure
- **photoroom.csv**: Photo-to-room assignments  
- **Surface crops**: Now uses local directories automatically
  - Floor crops: `data/processed/rectified_crops/floor/`
  - Wall crops: `data/processed/rectified_crops/wall/`
  - Ceiling crops: `data/processed/rectified_crops/ceiling/`

## Local Crop Directory Setup

The application now uses local directories instead of requiring ZIP file uploads for surface crops. This provides:
- **Better performance**: No need to upload large ZIP files
- **Memory efficiency**: Optimized loading of crop files
- **Resource management**: Automatic limits to prevent memory issues

To verify your crop directories are ready:
```bash
python test_local_crops.py
```

Current crop statistics:
- Floor: ~9,766 PNG files
- Wall: ~20,652 PNG files  
- Ceiling: ~9,541 PNG files
- Total: ~39,959 crop files available

## 🚀 Cloud GPU Deployment

### **🆓 Google Colab (Recommended - FREE GPU)**
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sujith-2210/Floor-Plan-X/blob/main/deploy-colab.ipynb)

**5-minute setup with free T4 GPU!** See [Colab Guide](README-Colab.md)

### **💰 Azure Production Deployment**
For production use with dedicated resources, see [Azure Deployment Guide](README-Azure.md).

```bash
chmod +x deploy-azure.sh
./deploy-azure.sh
```

## Troubleshooting

- **Memory issues**: Reduce batch size in config
- **Model download fails**: Check internet connection
- **CUDA errors**: Ensure PyTorch CUDA version matches your GPU
- **Import errors**: Verify Plan2Scene repository is cloned correctly
- **Azure deployment**: See README-Azure.md for GPU-specific issues
