#!/bin/bash

# Azure deployment script for Plan2Scene
set -e

echo "🚀 Deploying Plan2Scene to Azure..."

# Configuration
RESOURCE_GROUP="plan2scene-rg"
LOCATION="eastus"
ACR_NAME="plan2sceneregistry"
STORAGE_ACCOUNT="plan2scenedata"
CONTAINER_NAME="plan2scene-app"

# Create resource group
echo "📦 Creating resource group..."
az group create --name $RESOURCE_GROUP --location $LOCATION

# Create Azure Container Registry
echo "🏗️ Creating container registry..."
az acr create --resource-group $RESOURCE_GROUP --name $ACR_NAME --sku Standard --admin-enabled true

# Create storage account for data
echo "💾 Creating storage account..."
az storage account create \
    --name $STORAGE_ACCOUNT \
    --resource-group $RESOURCE_GROUP \
    --location $LOCATION \
    --sku Standard_LRS

# Create file share for data
echo "📁 Creating file share..."
az storage share create \
    --name plan2scene-data \
    --account-name $STORAGE_ACCOUNT

# Build and push Docker image
echo "🐳 Building Docker image..."
az acr build --registry $ACR_NAME --image plan2scene:latest .

# Deploy container instance
echo "🚀 Deploying container instance..."
az container create \
    --resource-group $RESOURCE_GROUP \
    --name $CONTAINER_NAME \
    --image $ACR_NAME.azurecr.io/plan2scene:latest \
    --cpu 4 \
    --memory 16 \
    --gpu-count 1 \
    --gpu-sku V100 \
    --ports 8080 \
    --dns-name-label plan2scene-app \
    --environment-variables FLASK_ENV=production PYTHONPATH=/app/plan2scene/code/src \
    --azure-file-volume-share-name plan2scene-data \
    --azure-file-volume-account-name $STORAGE_ACCOUNT \
    --azure-file-volume-mount-path /app/data

# Get deployment info
echo "✅ Deployment complete!"
echo "📍 Application URL: http://plan2scene-app.$LOCATION.azurecontainer.io:8080"

# Show container logs
echo "📋 Container logs:"
az container logs --resource-group $RESOURCE_GROUP --name $CONTAINER_NAME