import os
import io
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import List 
import uvicorn
import warnings

warnings.filterwarnings('ignore')

class RobustDetector(nn.Module):
    def __init__(self):
        super(RobustDetector, self).__init__()
        
        self.model = models.resnet18(pretrained=False)
        num_ftrs = self.model.fc.in_features
        
        # Classifier
        self.model.fc = nn.Linear(num_ftrs, 1)
        
    def forward(self, x):
        return self.model(x)

# ==========================================
# MODEL LOADING
# ==========================================
class MorphingDetector:
    def __init__(self, model_path="models/detector_best.pth"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        try:
            self.model = RobustDetector().to(self.device)
            
            # Load the trained weights
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict, strict=False)
            self.model.eval()
            print(f" Model loaded successfully from {model_path}")
            
            # Define the same transforms as in training
            self.transform = transforms.Compose([
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            self.model = None
            self.transform = None
    
    def predict(self, image):
        """Predict if an image is morphed or real."""
        if self.model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        # Convert to RGB
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Apply transforms
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Make prediction
        with torch.no_grad():
            output = self.model(input_tensor)
            probability = torch.sigmoid(output).item()
            
        # Return result
        is_morphed = probability > 0.7
        return {
            "is_morphed": is_morphed,
            "confidence": probability,
            "prediction": "MORPHED" if is_morphed else "REAL"
        }

# ==========================================
# FASTAPI APPLICATION
# ==========================================
app = FastAPI(title="Morphing Detection API", description="API to detect morphed face images")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the detector
detector = None

@app.on_event("startup")
async def startup_event():
    """Initialize the detector on startup."""
    global detector
    try:
        detector = MorphingDetector()
    except Exception as e:
        print(f"Failed to initialize detector: {e}")

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Morphing Detection API",
        "status": "active" if detector else "inactive",
        "model_loaded": detector is not None,
        "endpoints": {
            "predict": "/predict (Supports single or multiple files)",
            "health": "/health",
            "model_info": "/model/info"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy" if detector else "unhealthy",
        "device": str(detector.device) if detector else None,
        "model_loaded": detector is not None
    }

@app.get("/model/info")
async def model_info():
    """Get information about the loaded model."""
    if not detector:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Count parameters
        total_params = sum(p.numel() for p in detector.model.parameters())
        trainable_params = sum(p.numel() for p in detector.model.parameters() if p.requires_grad)
        
        return {
            "model_type": "RobustDetector",
            "base_model": "ResNet18",
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "device": str(detector.device),
            "input_size": "3x128x128"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting model info: {str(e)}")

@app.post("/predict")
async def predict_morphing(files: List[UploadFile] = File(...)):

    if not detector:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    results = []
    
    for file in files:
        # Initialize result dictionary with filename
        file_result = {
            "filename": file.filename,
            "status": "success",
            "is_morphed": None,
            "confidence": None,
            "prediction": None,
            "error": None
        }

        # Check file type
        if not file.content_type.startswith('image/'):
            file_result["status"] = "failed"
            file_result["error"] = "File must be an image"
            results.append(file_result)
            continue
        
        try:
            # Read and process the image
            contents = await file.read()
            image = Image.open(io.BytesIO(contents))
            
            # Make prediction
            prediction = detector.predict(image)
            
            # Update result dictionary with prediction data
            file_result.update(prediction)
            results.append(file_result)
            
        except Exception as e:
            file_result["status"] = "failed"
            file_result["error"] = str(e)
            results.append(file_result)
    
    return JSONResponse(content=results)

# Run the app
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)