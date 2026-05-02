from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.schema import StudentInput
from backend.app.predictor import predict_performance
from backend.app.intervention import get_risk_level, get_interventions

app = FastAPI(
    title="Student Performance Prediction API",
    description="API for predicting student academic performance category.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "Student Performance Prediction API is running successfully."
    }


@app.post("/predict")
def predict(student: StudentInput):
    student_data = student.dict()

    predicted_performance, confidence = predict_performance(student_data)
    risk_level = get_risk_level(predicted_performance)
    interventions = get_interventions(student_data, predicted_performance)

    return {
        "predicted_performance": predicted_performance,
        "confidence": confidence,
        "risk_level": risk_level,
        "interventions": interventions
    }
