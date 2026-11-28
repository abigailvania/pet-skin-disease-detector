from pydantic import BaseModel, Field


class ImageSize(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class Classification(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1)
    probabilities: dict[str, float]


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float = Field(ge=0, le=1)
    bounding_box: BoundingBox


class DetectionResult(BaseModel):
    number_of_lesions: int = Field(ge=0)
    detections: list[Detection]


class Segmentation(ImageSize):
    lesion_area_percentage: float = Field(ge=0, le=100)
    mask_png_base64: str


class PredictionResponse(BaseModel):
    image: ImageSize
    classification: Classification
    detection: DetectionResult
    segmentation: Segmentation
