from fastapi import FastAPI
from backend.api.predict import router as predict_router

app = FastAPI(
    title="Pet Skin Disease Detector",
    version="1.0.0"
)

app.include_router(predict_router, prefix="/api")

@app.get("/")
def root():
    return { "message": "Pet Skin Disease Detector" }

@app.get("/health")
def root():
    return { "status": "ok" }