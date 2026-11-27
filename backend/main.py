from contextlib import asynccontextmanager

from fastapi import FastAPI
from backend.api.predict import router as predict_router
from backend.services.inference_service import InferenceService
from backend.services.model_service import ModelService


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.inference = InferenceService(ModelService())
    yield

app = FastAPI(
    title="Pet Skin Disease Detector",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(predict_router, prefix="/api")

@app.get("/")
def root():
    return { "message": "Pet Skin Disease Detector" }

@app.get("/health")
def health():
    return { "status": "ok" }
