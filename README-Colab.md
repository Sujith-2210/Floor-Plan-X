# Floor-Plan-X - Google Colab Deployment

🏠 **Plan2Scene** running on Google Colab with **FREE GPU** support!

## 🚀 Quick Start (5 minutes)

### **Step 1: Open Google Colab**
1. Go to: https://colab.research.google.com/
2. Click "GitHub" tab
3. Enter: `Sujith-2210/Floor-Plan-X`
4. Select: `deploy-colab.ipynb`

### **Step 2: Enable GPU**
1. Runtime → Change runtime type
2. Hardware accelerator → **GPU**
3. GPU type → **T4** (free tier)
4. Save

### **Step 3: Get ngrok Token (Free)**
1. Sign up at: https://ngrok.com/
2. Go to: https://dashboard.ngrok.com/get-started/your-authtoken
3. Copy your auth token

### **Step 4: Run the Notebook**
1. Run all cells in order (Ctrl+F9)
2. Enter your ngrok token when prompted
3. Wait for setup to complete (~5 minutes)
4. Access your app via the public URL!

## 📊 **What You Get**

- ✅ **Free T4 GPU** (15GB VRAM)
- ✅ **12-16GB RAM**
- ✅ **12-hour sessions**
- ✅ **Public web interface**
- ✅ **39,959 crop files** ready to use
- ✅ **Full Plan2Scene functionality**

## 📁 **Data Upload Options**

### **Option 1: Google Drive (Recommended)**
```python
# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Copy your crop files
!cp -r '/content/drive/MyDrive/plan2scene-data/rectified_crops' data/processed/
```

### **Option 2: Direct Upload**
```python
# Upload ZIP file directly to Colab
from google.colab import files
uploaded = files.upload()

# Extract
!unzip rectified_crops.zip -d data/processed/
```

### **Option 3: Kaggle Dataset**
```python
# Download from Kaggle
!pip install kaggle
!kaggle datasets download -d your-username/plan2scene-crops
!unzip plan2scene-crops.zip -d data/processed/
```

## 🎯 **Usage Instructions**

1. **Access the app** via ngrok URL
2. **Upload files**:
   - `scene.json` (your floorplan)
   - `photoroom.csv` (photo assignments)
3. **Click "Generate 3D Scene"**
4. **Wait for processing** (~2-5 minutes with GPU)
5. **Download results**

## 📈 **Performance**

| Environment | Processing Time | GPU Memory |
|-------------|----------------|------------|
| **Local CPU** | 15-20 minutes | N/A |
| **Colab T4** | **2-3 minutes** | 12-15GB |
| **Colab V100** | **1-2 minutes** | 14-16GB |

## 🔧 **Troubleshooting**

### **"GPU not available"**
- Check Runtime → Change runtime type → GPU
- Restart runtime if needed

### **"ngrok tunnel failed"**
- Verify your ngrok auth token
- Try a different port: `ngrok.connect(8081)`

### **"Out of memory"**
- Restart runtime: Runtime → Restart runtime
- Reduce batch size in the notebook

### **"Session timeout"**
- Sessions last 12 hours maximum
- Save your work to Google Drive
- Re-run the notebook to continue

## 💾 **Saving Your Work**

### **Save Models/Results**
```python
# Save to Google Drive
!cp -r outputs/ '/content/drive/MyDrive/plan2scene-results/'
!cp -r trained_models/ '/content/drive/MyDrive/plan2scene-models/'
```

### **Download Results**
```python
# Download processed scenes
from google.colab import files
files.download('outputs/your-scene.json')
```

## 🔄 **Updating the Code**

```python
# Pull latest changes
%cd /content/Floor-Plan-X
!git pull origin main

# Restart the app
# Re-run the last cell to restart with updates
```

## 📱 **Mobile Access**

The ngrok URL works on mobile devices too! Share the link to access your Plan2Scene app from anywhere.

## 🆓 **Cost Breakdown**

- **Google Colab**: FREE (with usage limits)
- **ngrok**: FREE (with bandwidth limits)
- **GitHub**: FREE (public repository)
- **Total**: **$0/month** 🎉

## 🎓 **Learning Resources**

- **Plan2Scene Paper**: [Link to paper]
- **Google Colab Guide**: https://colab.research.google.com/
- **ngrok Documentation**: https://ngrok.com/docs

## 🤝 **Contributing**

1. Fork the repository
2. Make your changes
3. Test on Colab
4. Submit a pull request

## 📞 **Support**

- **Issues**: Create a GitHub issue
- **Colab Problems**: Check Google Colab FAQ
- **GPU Issues**: Verify GPU quota and availability

---

## 🎉 **Ready to Start?**

Click here to open in Colab: 
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sujith-2210/Floor-Plan-X/blob/main/deploy-colab.ipynb)

**Happy 3D scene generation!** 🏠✨