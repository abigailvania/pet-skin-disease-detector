import json
import os

from backend.config import (CLASSIFICATION_MODEL_PATH, DETECTION_MODEL_PATH, SEGMENTATION_MODEL_PATH, CLASS_NAMES_PATH)


class ModelService:
    def __init__(self):
        os.environ.setdefault("YOLO_CONFIG_DIR", str(DETECTION_MODEL_PATH.parent.parent))
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        import tensorflow as tf
        from ultralytics import YOLO

        with CLASS_NAMES_PATH.open(encoding="utf-8") as file:
            self.class_names = json.load(file)

        with tf.device("/CPU:0"):
            self.classification_model = tf.keras.models.load_model(CLASSIFICATION_MODEL_PATH, compile=False)
            self.segmentation_model = tf.keras.models.load_model(SEGMENTATION_MODEL_PATH, compile=False)

        if self.classification_model.output_shape[-1] != len(self.class_names):
            raise ValueError("Classifier output size does not match class_names.json.")

        if not DETECTION_MODEL_PATH.is_file():
            raise FileNotFoundError(DETECTION_MODEL_PATH)
        self.detection_model = YOLO(str(DETECTION_MODEL_PATH))
        if self.detection_model.task != "detect":
            raise ValueError("The YOLO checkpoint must be an object detection model.")
