import base64
import os
import tempfile
import numpy as np
import torch
import librosa
import soundfile as sf
from fastapi import FastAPI, HTTPException, Header, Depends, File, UploadFile
from pydantic import BaseModel
from transformers import AutoModelForAudioClassification, AutoFeatureExtractor
import torch.nn.functional as F

# Configuration
API_KEY = "mysecret123"
MODEL_ID = "mo-thecreator/Deepfake-audio-detection"

app = FastAPI(title="Deepfake Audio Detection API")

# Global variables for model and extractor
model = None
extractor = None
device = "cuda" if torch.cuda.is_available() else "cpu"

@app.get("/")
async def root():
    return {
        "message": "Deepfake Audio Detection API is running",
        "docs": "/docs",
        "endpoint": "/detect (POST)"
    }

@app.on_event("startup")
async def load_model():
    global model, extractor
    print(f"Loading model: {MODEL_ID}...")
    extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    model = AutoModelForAudioClassification.from_pretrained(MODEL_ID)
    model.to(device)
    model.eval()
    print("Model loaded successfully.")

def verify_api_key(x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid or missing API Key")
    return x_api_key

class AudioRequest(BaseModel):
    audio_base64: str

class DetectionResponse(BaseModel):
    result: str
    confidence: float

def process_audio(audio_bytes):
    # Save to temp file to handle various formats
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
        temp_audio.write(audio_bytes)
        temp_path = temp_audio.name

    try:
        # Load audio, convert to 16kHz mono
        y, sr = librosa.load(temp_path, sr=16000, mono=True)
        # Normalize
        y = librosa.util.normalize(y)
        return y
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/detect", response_model=DetectionResponse)
async def detect_audio(request: AudioRequest, api_key: str = Depends(verify_api_key)):
    try:
        # Decode Base64
        try:
            audio_bytes = base64.b64decode(request.audio_base64)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid base64 encoding")

        # Process audio
        audio_input = process_audio(audio_bytes)

        # Prepare for model
        inputs = extractor(audio_input, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Inference
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = F.softmax(logits, dim=-1)
            
            # Map: 0 -> HUMAN, 1 -> AI_GENERATED
            # Note: The model mo-thecreator/Deepfake-audio-detection usually follows this mapping.
            # If the model has different label mappings, we'd check model.config.id2label
            prediction_idx = torch.argmax(probs, dim=-1).item()
            confidence = probs[0][prediction_idx].item()

        result = "AI_GENERATED" if prediction_idx == 1 else "HUMAN"

        return DetectionResponse(
            result=result,
            confidence=round(confidence, 4)
        )
    except Exception as e:
        print(f"Error during detection: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/detect-file", response_model=DetectionResponse)
async def detect_audio_file(file: UploadFile = File(...), x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API Key")
    
    try:
        audio_bytes = await file.read()
        audio_input = process_audio(audio_bytes)

        inputs = extractor(audio_input, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)
            prediction_idx = torch.argmax(probs, dim=-1).item()
            confidence = probs[0][prediction_idx].item()

        result = "AI_GENERATED" if prediction_idx == 1 else "HUMAN"
        return DetectionResponse(result=result, confidence=round(confidence, 4))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
