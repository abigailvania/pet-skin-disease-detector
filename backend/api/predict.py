from fastapi import APIRouter, File, UploadFile, HTTPException
from backend.utils.image_utils import load_image

router = APIRouter()

@router.post("/predict")
async def predict (file: UploadFile = File(...)):
    if file.content_type not in [ "image/jpeg", "image/png" ]:
        raise HTTPException(400, "Only support JPEG and PNG.")

    file_bytes = await file.read()
    image = load_image

    return {
        "success": True,
        "message": "Image received"
    }