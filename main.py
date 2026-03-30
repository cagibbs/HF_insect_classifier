# main.py (or app.py)
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import onnxruntime as ort
import numpy as np
# your preprocessing imports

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
session = ort.InferenceSession("insect_classifier.onnx")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    
    # Your preprocessing function
    processed_audio = preprocess_audio(audio_bytes)
    
    # Inference
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    result = session.run([output_name], {input_name: processed_audio})
    
    return {"prediction": result[0].tolist(), "confidence": float(result[0].max())}

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)