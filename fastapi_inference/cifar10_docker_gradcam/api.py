from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
import io
import os
import base64
import numpy as np
import cv2
from typing import Dict

app = FastAPI(title="CIFAR-10 Classifier API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']

model = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

def load_model(model_path: str, model_type: str = "resnet18"):
    global model
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    if model_type == "resnet18":
        model = models.resnet18(weights=None)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 10)
    
    checkpoint = torch.load(model_path, map_location=device)
    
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

class GradCAM:
    def __init__(self, model, target_layer):
        """
        This is just initializing the necesary elements for the GradCAM
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_image, target_class=None):
        """
        Generate Grad-CAM heatmap
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_image)
        
        # Use predicted class if not specified
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        target = output[0, target_class]
        target.backward()
        
        # Get gradients and activations
        gradients = self.gradients[0]  # [C, H, W]
        activations = self.activations[0]  # [C, H, W]
        
        # Global average pooling on gradients
        weights = gradients.mean(dim=(1, 2))  # [C]
        
        # Weighted combination
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # ReLU and normalize
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.cpu().numpy()


def visualize_gradcam_misclass(
    model,
    image,  # Expected: tensor with shape [1, C, H, W]
    device,
    target_layer,
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
):
    
    gradcam = GradCAM(model, target_layer)
    
    # Move image to device
    img_tensor = image.to(device)
    
    # Generate CAM (this needs the tensor, not numpy)
    cam = gradcam.generate_cam(img_tensor, target_class=None)  # Returns numpy array [H, W]
    
    # Get prediction for reference
    with torch.no_grad():
        output = model(img_tensor)
        pred = output.argmax(1).item()
        conf = torch.softmax(output, 1).max().item()
    
    # Convert tensor to numpy: [1, C, H, W] -> [H, W, C]
    img_np = img_tensor[0].cpu().permute(1, 2, 0).numpy()
    img_np = img_np * std + mean
    img_np = np.clip(img_np, 0, 1)
    img_np = (img_np * 255).astype(np.uint8)
    
    # Process CAM
    cam_uint8 = (cam * 255).astype(np.uint8)
    cam_resized = cv2.resize(cam_uint8, (img_np.shape[1], img_np.shape[0]))
    heatmap = cv2.applyColorMap(cam_resized, cv2.COLORMAP_JET)
    
    # Convert BGR to RGB (OpenCV uses BGR)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Overlay
    overlay = cv2.addWeighted(img_np, 0.5, heatmap, 0.5, 0)
    
    return overlay, output

@app.on_event("startup")
async def startup_event():
    # Read from environment variables (for Docker)
    MODEL_PATH = os.getenv("MODEL_PATH", "best_resnet18.pth")
    MODEL_TYPE = os.getenv("MODEL_TYPE", "resnet18")
    
    try:
        load_model(MODEL_PATH, MODEL_TYPE)
    except Exception as e:
        print(f"⚠️ Warning: Could not load model: {e}")

@app.get("/")
async def root():
    return {
        "status": "running",
        "model_loaded": model is not None,
        "device": str(device),
        "classes": CLASS_NAMES
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> Dict:
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(device)

        # Get target layer for Grad-CAM (last conv layer of ResNet)
        target_layer = model.layer4[-1]
        
        overlay, output = visualize_gradcam_misclass(
            model=model,
            image=image_tensor,
            device=device,
            target_layer=target_layer
        )
        
        probabilities = torch.softmax(output, dim=1)[0]
        confidence, predicted_idx = torch.max(probabilities, 0)
        
        # Convert overlay to base64 for JSON serialization
        overlay_pil = Image.fromarray(overlay)
        buffered = io.BytesIO()
        overlay_pil.save(buffered, format="PNG")
        overlay_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        predicted_class = CLASS_NAMES[predicted_idx.item()]
        confidence_value = confidence.item()
        
        all_probs = {
            CLASS_NAMES[i]: float(probabilities[i].item())
            for i in range(len(CLASS_NAMES))
        }
        
        return {
            "predicted_class": predicted_class,
            "confidence": confidence_value,
            "all_probabilities": all_probs,
            "gradcam_overlay": overlay_base64  # Base64 encoded PNG image
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")