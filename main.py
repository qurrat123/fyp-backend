from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel   # ✅ add this import
from ml.goemotions import predict_emotion

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok"}

# Second endpoint(dummy check for the predict endpoint)

class PredictRequest(BaseModel):
    text: str

@app.post("/predict")
def predict(req: PredictRequest):
    # Get emotion prediction from GoEmotions model
    emotion_result = predict_emotion(req.text)
    
    return {
        "text_received": req.text,
        "emotion": emotion_result["emotion"],
        "emotion_probs": emotion_result["emotion_probs"],
        "phq8_score": 8.0,
        "phq8_binary": 0
    }
