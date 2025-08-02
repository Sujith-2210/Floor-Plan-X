#!/usr/bin/env python3
"""
Plan2Scene deployment script for Kaggle Notebooks
Upload this as a Kaggle notebook and run with GPU enabled
"""

import os
import subprocess
import sys

def setup_kaggle_environment():
    """Setup the Kaggle environment for Plan2Scene"""
    print("🔧 Setting up Kaggle environment...")
    
    # Check GPU
    try:
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
        print("✅ GPU detected:")
        print(result.stdout)
    except:
        print("⚠️ No GPU detected")
    
    # Install dependencies
    print("📦 Installing dependencies...")
    subprocess.run([sys.executable, '-m', 'pip', 'install', 
                   'torch', 'torchvision', 'torchaudio', '--index-url', 
                   'https://download.pytorch.org/whl/cu118'], check=True)
    
    subprocess.run([sys.executable, '-m', 'pip', 'install', 
                   'torch-geometric', 'flask', 'pandas', 'numpy', 
                   'pillow', 'pyyaml', 'scipy', 'scikit-learn', 
                   'matplotlib', 'opencv-python', 'imageio', 'tqdm'], check=True)

def setup_project():
    """Setup the Plan2Scene project"""
    print("📁 Setting up project structure...")
    
    # Create directories
    os.makedirs('data/processed/rectified_crops/floor', exist_ok=True)
    os.makedirs('data/processed/rectified_crops/wall', exist_ok=True)
    os.makedirs('data/processed/rectified_crops/ceiling', exist_ok=True)
    os.makedirs('uploads', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    
    # Set Python path
    os.environ['PYTHONPATH'] = '/kaggle/working/plan2scene/code/src'
    
    print("✅ Project structure created")

def download_sample_data():
    """Download or setup sample data"""
    print("📥 Setting up sample data...")
    
    # In Kaggle, you would typically:
    # 1. Add datasets to your notebook
    # 2. Copy from /kaggle/input/your-dataset/
    
    # Example:
    # if os.path.exists('/kaggle/input/plan2scene-crops'):
    #     subprocess.run(['cp', '-r', '/kaggle/input/plan2scene-crops/*', 
    #                    'data/processed/rectified_crops/'], check=True)
    
    print("💡 Upload your crop files as a Kaggle dataset and reference them here")

def start_app():
    """Start the Flask application"""
    print("🚀 Starting Plan2Scene application...")
    
    # Import and run the app
    try:
        import app
        app.app.run(host='0.0.0.0', port=8080, debug=False)
    except Exception as e:
        print(f"❌ Error starting app: {e}")

def main():
    """Main deployment function"""
    print("🎯 Plan2Scene - Kaggle Deployment")
    print("=" * 40)
    
    setup_kaggle_environment()
    setup_project()
    download_sample_data()
    
    print("\n🎉 Setup complete!")
    print("📝 Next steps:")
    print("1. Upload your crop files as a Kaggle dataset")
    print("2. Update the download_sample_data() function")
    print("3. Run start_app() to launch the application")
    print("4. Use Kaggle's notebook sharing to access the app")
    
    # Uncomment to auto-start the app
    # start_app()

if __name__ == "__main__":
    main()