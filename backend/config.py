from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

CLASSIFICATION_MODEL_PATH = BASE_DIR / "models/classification/best_model.keras"
DETECTION_MODEL_PATH = BASE_DIR / "models/detection/weights/best.pt"
SEGMENTATION_MODEL_PATH = BASE_DIR / "models/segmentation/best_unet.keras"

CLASS_NAMES_PATH = BASE_DIR / "backend/class_names.json"
