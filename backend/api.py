
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import torch
import torchvision.transforms as transforms
from PIL import Image
import cv2
import numpy as np
import io
import os
import time

from model import QCCNN

app = FastAPI(
    title="Cataract Detection Qiskit API",
    description="Quantum-Classical CNN (Qiskit + PyTorch) for automated cataract detection",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE = os.path.dirname(__file__)
# Updated to match the newly trained local model
MODEL_PATH = os.path.join(BASE, "Trained_models", "best_qccnn.pth")

# Global model state
model = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@app.on_event("startup")
def startup():
    global model
    try:
        print(f"Loading Improved QC-CNN model from {MODEL_PATH}")
        model = QCCNN()
        
        if os.path.exists(MODEL_PATH):
            # Load weights
            checkpoint = torch.load(MODEL_PATH, map_location=device)
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                model.load_state_dict(checkpoint["state_dict"])
            else:
                model.load_state_dict(checkpoint)
        else:
            print(f"WARNING: Model weights file not found at {MODEL_PATH}!")
            
        model.to(device)
        model.eval()
        print("Improved QC-CNN Model successfully initialized.")
    except Exception as e:
        print(f"Error initializing QC-CNN: {e}")
        model = None

@app.get("/")
def root():
    return {
        "name": "Improved Cataract Detection API (Qiskit/PyTorch)",
        "model_loaded": model is not None,
        "resolution": "64x64",
        "channels": 1,
        "normalization": "[-1, 1]"
    }

@app.get("/health")
def health():
    return {
        "status": "ok" if model else "error",
        "model_loaded": model is not None,
        "device": str(device)
    }

def apply_clahe(img_gray):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img_gray)

def preprocess_image(file_bytes: bytes) -> torch.Tensor:
    # 1. Decode grayscale
    nparr = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Could not decode image")

    # 2. CLAHE enhancement (matches training pipeline)
    image = apply_clahe(image)

    # 3. Convert to 3-channel RGB for ResNet18 backbone
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    # 4. ImageNet normalization at 224x224 (matches training)
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    return transform(image).unsqueeze(0).to(device)

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    contents = await file.read()
    try:
        x = preprocess_image(contents)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image processing error: {e}")

    start_time = time.time()
    with torch.no_grad():
        # The model returns logits
        logits = model(x)
        prob = torch.sigmoid(logits).item()
    
    inference_time = (time.time() - start_time) * 1000

    # Threshold calibrated from training evaluation (ResNet18+Quantum v3)
    threshold = 0.24
    if prob >= threshold:
        label = "cataract"
        confidence = prob
    else:
        label = "normal"
        confidence = 1.0 - prob


    return {
        "prediction": label,
        "probability": round(confidence, 4),
        "model_type": "Improved QC-CNN (Qiskit)",
        "inference_time_ms": round(inference_time, 2),
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
