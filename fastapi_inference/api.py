from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
import io
import numpy as np
from typing import Dict, List

app = FastAPI(title="CIFAR-10 Classifier API")

# Enable CORS for Streamlit
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# CIFAR-10 class names
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']

# Global model variable
model = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize(224),  # ResNet expects 224x224
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],  # ImageNet stats
                        std=[0.229, 0.224, 0.225])
])

def load_model(model_path: str, model_type: str = "resnet18"):
    """
    Load trained ResNet model
    
    Args:
        model_path: Path to .pth file
        model_type: "resnet18" or "resnet50"
    """
    global model
    
    # Create model architecture
    if model_type == "resnet18":
        model = models.resnet18(weights=None)
    elif model_type == "resnet50":
        model = models.resnet50(weights=None)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    # Modify final layer for CIFAR-10 (10 classes)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 10)
    
    # Load weights
    checkpoint = torch.load(model_path, map_location=device)
    
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    print(f"✓ Model loaded: {model_type} on {device}")

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    # CHANGE THIS to your model path
    MODEL_PATH = "best_resnet18_partial_unfreeze.pth"
    MODEL_TYPE = "resnet18"  # or "resnet50"
    
    try:
        load_model(MODEL_PATH, MODEL_TYPE)
    except Exception as e:
        print(f"⚠️ Warning: Could not load model: {e}")
        print("API will start but predictions will fail until model is loaded")

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "running",
        "model_loaded": model is not None,
        "device": str(device),
        "classes": CLASS_NAMES
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> Dict:
    """
    Predict class for uploaded image
    
    Returns:
        {
            "predicted_class": "cat",
            "confidence": 0.95,
            "all_probabilities": {
                "airplane": 0.01,
                "automobile": 0.02,
                ...
            }
        }
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read and preprocess image
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Inference
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
            confidence, predicted_idx = torch.max(probabilities, 0)
        
        # Prepare response
        predicted_class = CLASS_NAMES[predicted_idx.item()]
        confidence_value = confidence.item()
        
        # All class probabilities
        all_probs = {
            CLASS_NAMES[i]: float(probabilities[i].item())
            for i in range(len(CLASS_NAMES))
        }
        
        return {
            "predicted_class": predicted_class,
            "confidence": confidence_value,
            "all_probabilities": all_probs
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")