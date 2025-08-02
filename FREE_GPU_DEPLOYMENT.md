# 🆓 Free GPU Deployment Guide for Plan2Scene

Since Azure isn't working, here are the best **FREE** alternatives with GPU support:

## 🥇 **Google Colab (Recommended)**

### **Why Choose Colab:**
- ✅ **Free T4/V100 GPU** (15GB VRAM)
- ✅ **12-16GB RAM**
- ✅ **100GB storage** per session
- ✅ **12-hour sessions**
- ✅ **Easy setup** with Jupyter notebooks

### **Setup Steps:**
1. **Open Google Colab**: https://colab.research.google.com/
2. **Upload the notebook**: `deploy-colab.ipynb`
3. **Enable GPU**: Runtime → Change runtime type → GPU
4. **Run all cells** in order
5. **Access via ngrok URL**

### **Data Upload Options:**
- **Google Drive**: Mount and copy your 40K crop files
- **Kaggle Datasets**: Link public datasets
- **Direct Upload**: For smaller files

---

## 🥈 **Kaggle Notebooks**

### **Why Choose Kaggle:**
- ✅ **Free P100/T4 GPU** (16GB VRAM)
- ✅ **16GB RAM**
- ✅ **20GB storage** + datasets
- ✅ **30 hours/week** (verified accounts)
- ✅ **Public datasets** integration

### **Setup Steps:**
1. **Create Kaggle account**: https://kaggle.com/
2. **Create new notebook** with GPU enabled
3. **Upload `deploy-kaggle.py`**
4. **Add your crop files** as a dataset
5. **Run the deployment script**

---

## 🥉 **Hugging Face Spaces**

### **Why Choose HF Spaces:**
- ✅ **Free T4 GPU** (community tier)
- ✅ **16GB RAM**
- ✅ **Persistent storage**
- ✅ **Public web interface**
- ✅ **No time limits**

### **Setup Steps:**
1. **Create HF account**: https://huggingface.co/
2. **Create new Space** with Gradio SDK
3. **Upload `deploy-huggingface.py`** as `app.py`
4. **Add your project files**
5. **Enable GPU** in Space settings

---

## 🚀 **Quick Start - Google Colab (5 minutes)**

### **Step 1: Prepare Your Data**
```bash
# Zip your crop files locally
zip -r rectified_crops.zip data/processed/rectified_crops/
```

### **Step 2: Open Colab**
1. Go to https://colab.research.google.com/
2. Upload `deploy-colab.ipynb`
3. Runtime → Change runtime type → GPU (T4)

### **Step 3: Run the Notebook**
```python
# Cell 1: Check GPU
!nvidia-smi

# Cell 2: Install dependencies  
!pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
!pip install -r requirements-free-gpu.txt

# Cell 3: Upload your project
# Upload rectified_crops.zip and extract

# Cell 4: Start the app
!python app.py
```

### **Step 4: Access Your App**
- Get ngrok URL from the output
- Open in browser
- Upload scene.json and photoroom.csv
- Process your scenes!

---

## 📊 **Platform Comparison**

| Platform | GPU | RAM | Storage | Time Limit | Best For |
|----------|-----|-----|---------|------------|----------|
| **Colab** | T4/V100 | 12-16GB | 100GB | 12h | Quick testing |
| **Kaggle** | P100/T4 | 16GB | 20GB+datasets | 30h/week | Development |
| **HF Spaces** | T4 | 16GB | Persistent | No limit | Production demo |
| **Paperspace** | M4000 | 8GB | 5GB | 6h | Learning |

---

## 💡 **Pro Tips for Free GPU Usage**

### **Maximize Session Time:**
- **Save checkpoints** regularly
- **Use Google Drive** for persistence
- **Download results** before timeout

### **Optimize Performance:**
- **Enable mixed precision**: `torch.cuda.amp`
- **Use smaller batch sizes**: Start with 16-32
- **Monitor GPU memory**: `torch.cuda.memory_summary()`

### **Data Management:**
- **Compress crop files**: Use ZIP/TAR
- **Use cloud storage**: Google Drive, Dropbox
- **Cache processed data**: Save embeddings

---

## 🔧 **Troubleshooting**

### **Common Issues:**

**"GPU not available"**
```python
# Check GPU status
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name())
```

**"Out of memory"**
```python
# Reduce batch size in app.py
"bs": 16 if torch.cuda.is_available() else 8
```

**"Session timeout"**
```python
# Save progress regularly
torch.save(model.state_dict(), 'checkpoint.pth')
```

---

## 🎯 **Recommended Workflow**

### **For Development:**
1. **Start with Colab** for quick testing
2. **Use Kaggle** for longer development sessions
3. **Deploy to HF Spaces** for sharing

### **For Production:**
1. **Develop on Colab/Kaggle**
2. **Deploy to HF Spaces** for public access
3. **Consider paid GPU** when ready to scale

---

## 📞 **Getting Help**

### **Platform Support:**
- **Colab**: Google Colab Community
- **Kaggle**: Kaggle Forums
- **HF Spaces**: Hugging Face Discord

### **Plan2Scene Issues:**
- Check GPU compatibility
- Monitor memory usage
- Verify data paths

---

## 🎉 **Ready to Deploy?**

Choose your platform and follow the guide above. **Google Colab** is recommended for beginners - you can have Plan2Scene running with GPU acceleration in under 10 minutes!

**Need help?** The deployment scripts handle most of the setup automatically.