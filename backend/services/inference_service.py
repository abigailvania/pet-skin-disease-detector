import base64
from io import BytesIO
from threading import Lock

import numpy as np
import tensorflow as tf
from PIL import Image

from backend.utils.image_utils import (
    preprocess_classification_image,
    preprocess_segmentation_image,
)


class InferenceService:
    def __init__(self, model_service):
        self.models = model_service
        self.lock = Lock()

    def predict(self, image):
        classification_input = preprocess_classification_image(image)
        segmentation_input = preprocess_segmentation_image(image)

        with self.lock, tf.device("/CPU:0"):
            scores = self.models.classification_model(classification_input, training=False)[0].numpy()
            detection = self.models.detection_model.predict(
                source=image, conf=0.25, imgsz=640, device="cpu", verbose=False
            )[0]
            mask_scores = self.models.segmentation_model(segmentation_input, training=False)[0].numpy()

        probabilities = dict(zip(self.models.class_names, map(float, scores), strict=True))
        label = max(probabilities, key=probabilities.__getitem__)

        detections = []
        for box in detection.boxes:
            class_id = int(box.cls.item())
            detections.append({
                "class_id": class_id,
                "class_name": detection.names[class_id],
                "confidence": float(box.conf.item()),
                "bounding_box": dict(zip(("x1", "y1", "x2", "y2"), box.xyxy[0].tolist(), strict=True)),
            })

        mask = mask_scores[:, :, 0] >= 0.5
        png = BytesIO()
        Image.fromarray(mask.astype(np.uint8) * 255).save(png, format="PNG")

        return {
            "image": {"width": image.width, "height": image.height},
            "classification": {
                "label": label,
                "confidence": probabilities[label],
                "probabilities": probabilities,
            },
            "detection": {"number_of_lesions": len(detections), "detections": detections},
            "segmentation": {
                "width": mask.shape[1],
                "height": mask.shape[0],
                "lesion_area_percentage": float(mask.mean() * 100),
                "mask_png_base64": base64.b64encode(png.getvalue()).decode("ascii"),
            },
        }
