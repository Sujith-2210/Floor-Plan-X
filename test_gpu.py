#!/usr/bin/env python3
"""
Test GPU availability and performance for Azure deployment
"""

import torch
import time
import sys

def test_gpu_availability():
    """Test if GPU is available and working"""
    print("🔍 Testing GPU Availability")
    print("=" * 40)
    
    # Check CUDA availability
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    
    if cuda_available:
        # GPU information
        gpu_count = torch.cuda.device_count()
        print(f"GPU Count: {gpu_count}")
        
        for i in range(gpu_count):
            props = torch.cuda.get_device_properties(i)
            print(f"GPU {i}: {props.name}")
            print(f"  Memory: {props.total_memory / 1024**3:.1f} GB")
            print(f"  Compute Capability: {props.major}.{props.minor}")
        
        # Set device
        device = torch.device("cuda")
        print(f"Using device: {device}")
        
        return device
    else:
        print("⚠️  No GPU available, using CPU")
        return torch.device("cpu")

def test_gpu_performance(device):
    """Test GPU performance with tensor operations"""
    print(f"\n🚀 Testing Performance on {device}")
    print("=" * 40)
    
    # Test tensor operations
    sizes = [1000, 2000, 4000]
    
    for size in sizes:
        print(f"\nTesting {size}x{size} matrix operations...")
        
        # Create tensors
        start_time = time.time()
        a = torch.randn(size, size, device=device)
        b = torch.randn(size, size, device=device)
        creation_time = time.time() - start_time
        
        # Matrix multiplication
        start_time = time.time()
        c = torch.mm(a, b)
        mm_time = time.time() - start_time
        
        # Synchronize GPU operations
        if device.type == 'cuda':
            torch.cuda.synchronize()
        
        print(f"  Creation: {creation_time:.4f}s")
        print(f"  Matrix Mult: {mm_time:.4f}s")
        print(f"  Result shape: {c.shape}")

def test_model_loading(device):
    """Test loading a simple model on GPU"""
    print(f"\n🧠 Testing Model Loading on {device}")
    print("=" * 40)
    
    try:
        # Create a simple model
        model = torch.nn.Sequential(
            torch.nn.Linear(1000, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 10)
        )
        
        # Move to device
        model = model.to(device)
        print(f"✅ Model loaded on {device}")
        
        # Test forward pass
        input_tensor = torch.randn(32, 1000, device=device)
        
        start_time = time.time()
        with torch.no_grad():
            output = model(input_tensor)
        inference_time = time.time() - start_time
        
        if device.type == 'cuda':
            torch.cuda.synchronize()
        
        print(f"✅ Forward pass completed")
        print(f"  Input shape: {input_tensor.shape}")
        print(f"  Output shape: {output.shape}")
        print(f"  Inference time: {inference_time:.4f}s")
        
        return True
        
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False

def test_memory_usage(device):
    """Test GPU memory usage"""
    if device.type != 'cuda':
        print("\n⚠️  Skipping memory test (CPU mode)")
        return
    
    print(f"\n💾 Testing GPU Memory Usage")
    print("=" * 40)
    
    # Get initial memory
    torch.cuda.empty_cache()
    initial_memory = torch.cuda.memory_allocated()
    max_memory = torch.cuda.max_memory_allocated()
    total_memory = torch.cuda.get_device_properties(0).total_memory
    
    print(f"Initial memory: {initial_memory / 1024**2:.1f} MB")
    print(f"Total memory: {total_memory / 1024**3:.1f} GB")
    
    # Allocate some tensors
    tensors = []
    for i in range(5):
        tensor = torch.randn(1000, 1000, device=device)
        tensors.append(tensor)
        current_memory = torch.cuda.memory_allocated()
        print(f"After tensor {i+1}: {current_memory / 1024**2:.1f} MB")
    
    # Clean up
    del tensors
    torch.cuda.empty_cache()
    final_memory = torch.cuda.memory_allocated()
    print(f"After cleanup: {final_memory / 1024**2:.1f} MB")

def main():
    """Run all GPU tests"""
    print("🧪 Plan2Scene GPU Test Suite")
    print("============================")
    
    # Test GPU availability
    device = test_gpu_availability()
    
    # Test performance
    test_gpu_performance(device)
    
    # Test model loading
    model_success = test_model_loading(device)
    
    # Test memory usage
    test_memory_usage(device)
    
    # Summary
    print("\n📊 Test Summary")
    print("=" * 40)
    
    if device.type == 'cuda':
        print("✅ GPU acceleration available")
        print("✅ CUDA operations working")
        if model_success:
            print("✅ Model loading successful")
        print("🚀 Ready for Azure GPU deployment!")
        return 0
    else:
        print("⚠️  Running on CPU")
        print("💡 Deploy to Azure GPU instance for better performance")
        return 1

if __name__ == "__main__":
    sys.exit(main())