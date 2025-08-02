#!/bin/bash

echo "Setting up Plan2Scene Application..."

# Create main project directory
mkdir -p plan2scene-app
cd plan2scene-app

# Create directory structure
mkdir -p templates uploads outputs
mkdir -p data/processed/{archs,rectified_crops/{floor,wall,ceiling},photo_assignments}
mkdir -p trained_models/{texture_gen/v2/checkpoints,texture_prop/v2/checkpoints}
mkdir -p conf/plan2scene/{texture_prop_conf,texture_synth_conf}

# Clone Plan2Scene repository
echo "Cloning Plan2Scene repository..."
if [ ! -d "plan2scene" ]; then
    git clone https://github.com/3dlg-hcvc/plan2scene.git
fi

# Create Python virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install PyTorch (adjust for your system)
echo "Installing PyTorch..."
if [[ "$OSTYPE" == "darwin"* ]]; then
    # macOS - use MPS if available
    pip install torch torchvision torchaudio
elif command -v nvidia-smi &> /dev/null; then
    # NVIDIA GPU detected
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
else
    # CPU only
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
fi

# Install other dependencies
echo "Installing other dependencies..."
pip install flask werkzeug pandas pillow
pip install torch-geometric
pip install pyyaml requests urllib3

# Install Plan2Scene dependencies
echo "Installing Plan2Scene dependencies..."
cd plan2scene
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
fi
cd ..

# Create requirements.txt for the project
cat > requirements.txt << EOF
Flask==2.3.3
Werkzeug==2.3.7
torch>=1.9.0
torchvision>=0.10.0
torchaudio>=0.9.0
torch-geometric>=2.0.0
pandas>=1.3.0
Pillow>=8.3.0
numpy>=1.21.0
opencv-python>=4.5.0
scikit-image>=0.18.0
matplotlib>=3.4.0
tqdm>=4.62.0
pyyaml>=5.4.0
requests>=2.25.0
urllib3>=1.26.0
EOF

echo ""
echo "Setup complete!"
echo ""
echo "Next steps:"
echo "1. Copy your app.py to this directory"
echo "2. Copy your index.html to templates/ directory"
echo "3. Activate the virtual environment: source venv/bin/activate"
echo "4. Run the application: python app.py"
echo ""
echo "The application will automatically:"
echo "- Create configuration files"
echo "- Download required model weights (~2GB)"
echo "- Set up the processing pipeline"
