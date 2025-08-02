# Plan2Scene - Azure GPU Deployment

A GPU-optimized version of Plan2Scene for Microsoft Azure Cloud deployment.

## 🚀 Azure Deployment

### Prerequisites

- Azure CLI installed and configured
- Docker installed locally
- Azure subscription with GPU quota

### Quick Deploy

```bash
# Make deployment script executable
chmod +x deploy-azure.sh

# Run deployment
./deploy-azure.sh
```

### Manual Deployment

1. **Create Azure Resources**
```bash
# Create resource group
az group create --name plan2scene-rg --location eastus

# Create container registry
az acr create --resource-group plan2scene-rg --name plan2sceneregistry --sku Standard
```

2. **Build and Push Image**
```bash
# Build Docker image
az acr build --registry plan2sceneregistry --image plan2scene:latest .
```

3. **Deploy Container Instance**
```bash
# Deploy with GPU support
az container create \
    --resource-group plan2scene-rg \
    --name plan2scene-app \
    --image plan2sceneregistry.azurecr.io/plan2scene:latest \
    --cpu 4 \
    --memory 16 \
    --gpu-count 1 \
    --gpu-sku V100 \
    --ports 8080 \
    --dns-name-label plan2scene-app
```

## 🎯 GPU Optimizations

### Performance Improvements
- **CUDA acceleration** for neural network inference
- **Larger batch sizes** for GPU processing
- **Memory-optimized** crop loading based on GPU memory
- **Mixed precision** training support
- **Cached datasets** for faster loading

### Supported GPU SKUs
- **V100** (recommended) - 16GB VRAM
- **K80** - 12GB VRAM  
- **P100** - 16GB VRAM

## 📊 Expected Performance

| GPU Type | Processing Time | Memory Usage |
|----------|----------------|--------------|
| V100     | ~2-3 minutes   | 12-14GB      |
| P100     | ~4-5 minutes   | 10-12GB      |
| K80      | ~6-8 minutes   | 8-10GB       |
| CPU      | ~15-20 minutes | 4-6GB        |

## 🔧 Configuration

### Environment Variables
```bash
FLASK_ENV=production
PYTHONPATH=/app/plan2scene/code/src
CUDA_VISIBLE_DEVICES=0
```

### GPU Memory Management
The application automatically detects available GPU memory and adjusts:
- Batch sizes
- Crop loading limits
- Model precision

## 📁 Data Storage

### Azure File Share
- Mount point: `/app/data`
- Contains: Rectified crops, models, outputs
- Persistent across container restarts

### Local Directories
```
data/
├── processed/
│   └── rectified_crops/
│       ├── floor/     (9,766 files)
│       ├── wall/      (20,652 files)
│       └── ceiling/   (9,541 files)
└── input/
    └── photo_assignments/
```

## 🧪 Testing

### Health Check
```bash
curl http://your-app.eastus.azurecontainer.io:8080/test
```

### GPU Status
```bash
curl http://your-app.eastus.azurecontainer.io:8080/test | jq '.cuda_available'
```

## 💰 Cost Optimization

### Recommended Instance Types
- **Development**: Standard_NC6 (1x K80)
- **Production**: Standard_NC6s_v3 (1x V100)
- **High-throughput**: Standard_NC12s_v3 (2x V100)

### Auto-scaling
Configure based on processing queue length and GPU utilization.

## 🔍 Monitoring

### Azure Monitor
- GPU utilization
- Memory usage
- Processing times
- Error rates

### Application Logs
```bash
az container logs --resource-group plan2scene-rg --name plan2scene-app
```

## 🛠️ Troubleshooting

### Common Issues
1. **GPU not detected**: Check GPU quota and instance type
2. **Out of memory**: Reduce batch size or crop limits
3. **Slow processing**: Verify GPU acceleration is enabled

### Debug Commands
```bash
# Check GPU status
nvidia-smi

# Monitor GPU usage
watch -n 1 nvidia-smi

# Check CUDA version
python -c "import torch; print(torch.version.cuda)"
```

## 📈 Scaling

### Horizontal Scaling
Deploy multiple container instances with load balancer.

### Vertical Scaling
Upgrade to higher GPU SKUs for better performance.

## 🔐 Security

- Container runs as non-root user
- Network security groups restrict access
- Azure Key Vault for secrets management
- Private container registry

## 📞 Support

For Azure-specific issues:
- Check Azure Container Instances documentation
- Monitor Azure Service Health
- Review container logs for errors