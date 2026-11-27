import json
import tensorflow as tf

from ultralytics import YOLO
from backend.config import (CLASSIFICATION_MODEL_PATH, DETECTION_MODEL_PATH, SEGMENTATION_MODEL_PATH, CLASS_NAMES_PATH)

class ModelService:
    def __init__(self):
        self.classification_model = tf.keras.models.load_model(CLASSIFICATION_MODEL_PATH)
        self.detection_model = YOLO(str(DETECTION_MODEL_PATH))
        self.segmentation_model = tf.keras.models.load_model(SEGMENTATION_MODEL_PATH, compile=False)

        with open(CLASS_NAMES_PATH, "r") as file:
            self.class_name = json.load(file)