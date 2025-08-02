#!/usr/bin/env python3
"""
Setup verification script for Google Colab deployment
Run this to verify everything is working correctly
"""

import torch
import sys
import os
from pathlib import Path

def check_gpu():
    """Check GPU availability and specs"""
    print("🔍 GPU Check")
    print("-" * 30)
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name()
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"✅ GPU Available: {gpu_name}")
        print(f"✅ GPU Memory: {gpu_memory:.1f} GB")
        return True
    else:
        print("❌ No GPU available")
        print("💡 Enable GPU: Runtime → Change runtime type → GPU")
        return False

def check_dependencies():
    """Check if required packages are installed"""
    print("\n📦 Dependencies Check")
    print("-" * 30)
    
    required_packages = [
        'torch', 'torchvision', 'torch_geometric', 
        'flask', 'pandas', 'numpy', 'pillow', 
        'pyngrok', 'yaml'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package}")
            missing.append(package)
    
    return len(missing) == 0

def check_project_structure():
    """Check if project files are in place"""
    print("\n📁 Project Structure Check")
    print("-" * 30)
    
    required_files = [
        'app.py',
        'templates/index.html',
        'plan2scene/code/src',
        'data/processed/rectified_crops'
    ]
    
    missing = []
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✅ {file_path}")
        else:
            print(f"❌ {file_path}")
            missing.append(file_path)
    
    return len(missing) == 0

def check_data_availability():
    """Check if crop data is available"""
    print("\n🖼️ Data Availability Check")
    print("-" * 30)
    
    crop_dirs = [
        'data/processed/rectified_crops/floor',
        'data/processed/rectified_crops/wall', 
        'data/processed/rectified_crops/ceiling'
    ]
    
    total_files = 0
    for crop_dir in crop_dirs:
        if os.path.exists(crop_dir):
            files = [f for f in os.listdir(crop_dir) if f.endswith('.png')]
            file_count = len(files)
            total_files += file_count
            print(f"✅ {crop_dir}: {file_count} files")
        else:
            print(f"❌ {crop_dir}: Not found")
    
    print(f"📊 Total crop files: {total_files}")
    return total_files > 0

def check_python_path():
    """Check if Python path is set correctly"""
    print("\n🐍 Python Path Check")
    print("-" * 30)
    
    plan2scene_path = '/content/Floor-Plan-X/plan2scene/code/src'
    if plan2scene_path in sys.path or os.environ.get('PYTHONPATH', '').find('plan2scene') != -1:
        print("✅ Plan2Scene path configured")
        return True
    else:
        print("❌ Plan2Scene path not configured")
        print(f"💡 Add to Python path: sys.path.append('{plan2scene_path}')")
        return False

def main():
    """Run all checks"""
    print("🧪 Floor-Plan-X Colab Setup Verification")
    print("=" * 50)
    
    checks = [
        ("GPU", check_gpu()),
        ("Dependencies", check_dependencies()),
        ("Project Structure", check_project_structure()),
        ("Data Availability", check_data_availability()),
        ("Python Path", check_python_path())
    ]
    
    print("\n📊 Summary")
    print("=" * 50)
    
    passed = 0
    for check_name, result in checks:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{check_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nPassed: {passed}/{len(checks)} checks")
    
    if passed == len(checks):
        print("\n🎉 All checks passed! Ready to run Plan2Scene!")
        print("🚀 Next step: Run the Flask app with 'python app.py'")
        return True
    else:
        print("\n⚠️ Some checks failed. Please fix the issues above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)