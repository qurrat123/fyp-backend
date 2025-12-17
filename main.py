from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ml.goemotions import predict_emotion
from ml.daic import predict_phq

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
    text = req.text.strip()

    emotion_result = predict_emotion(text)
    phq_result = predict_phq(text)

    return {
        "emotion": emotion_result["emotion"],
        "emotion_probs": emotion_result["emotion_probs"],
        "phq8_score": phq_result["phq8_score"],
        "phq8_binary": phq_result["phq8_binary"],
    }
