from fastapi import APIRouter, File, UploadFile, HTTPException, Request
from PIL import Image
from backend.schemas.prediction import PredictionResponse
from backend.utils.image_utils import load_image

router = APIRouter()
MAX_UPLOAD_BYTES = 8 * 1024 * 1024

@router.post("/predict", response_model=PredictionResponse)
def predict(request: Request, file: UploadFile = File(...)):
    if file.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(415, "Upload a JPEG or PNG image.")

    file_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image exceeds the 8 MiB limit.")

    try:
        image = load_image(file_bytes)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise HTTPException(400, "Could not decode the image.") from error

    return request.app.state.inference.predict(image)
