from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import onnxruntime as ort
import numpy as np
import librosa
import io

app = FastAPI()

# Allow requests from your Netlify domain
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://your-netlify-site.netlify.app", "localhost:3000", "localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model once
# Load model once
try:
    session = ort.InferenceSession("insect_classifier.onnx")
except Exception as e:
    print(f"WARNING: Could not load ONNX model: {e}")
    print("The /predict endpoint will fail until the model is available")
    session = None

def preprocess_audio(audio_bytes):
    """
    Preprocess audio file using librosa with training parameters.
    Parameters: sr=48000, clip_duration=2.0, overlap=0.5, n_mels=128, fmax=20000, cutoff=1000
    """
    try:
        # Load audio from bytes
        audio_data, sr = librosa.load(io.BytesIO(audio_bytes), sr=48000)
        
        # Parameters from training
        clip_duration = 2.0
        overlap = 0.5
        n_mels = 128
        fmax = 20000
        cutoff = 1000
        
        # Calculate clip length in samples
        clip_length = int(clip_duration * sr)
        hop_length = int(clip_length * (1 - overlap))
        
        # Extract mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio_data,
            sr=sr,
            n_mels=n_mels,
            fmax=fmax
        )
        
        # Convert to log scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Apply high-pass filter (cutoff at 1000 Hz)
        # Remove low frequencies by zeroing out lower mel bins
        cutoff_bin = int(n_mels * cutoff / fmax)
        mel_spec_db[:cutoff_bin, :] = 0
        
        # Normalize to [-1, 1] range
        mel_spec_normalized = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)
        mel_spec_normalized = 2 * mel_spec_normalized - 1
        
        # Return as float32 array with batch dimension
        return np.expand_dims(mel_spec_normalized, axis=0).astype(np.float32)
        
    except Exception as e:
        raise ValueError(f"Error preprocessing audio: {str(e)}")

@app.get("/test")
async def test():
    return {"message": "API is working"}

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if session is None:
        return {"error": "Model not loaded", "prediction": None, "confidence": None}
    
    try:
        audio_bytes = await file.read()
        
        # Preprocess audio
        processed_audio = preprocess_audio(audio_bytes)
        
        # Inference
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        result = session.run([output_name], {input_name: processed_audio})
        
        return {"prediction": result[0].tolist(), "confidence": float(result[0].max())}
    
    except Exception as e:
        return {"error": str(e), "prediction": None, "confidence": None}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)