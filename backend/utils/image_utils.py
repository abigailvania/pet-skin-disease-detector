import io
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

# Ultralytics patches Image.open to install HEIF support on decode errors.
open_uploaded_image = Image.open

def load_image(file_bytes: bytes):
    with open_uploaded_image(io.BytesIO(file_bytes), formats=("JPEG", "PNG")) as image:
        return ImageOps.exif_transpose(image).convert("RGB")

def preprocess_classification_image(image):
    image_array = tf.image.resize(np.asarray(image), (224, 224))
    return tf.expand_dims(image_array, axis=0)

def preprocess_segmentation_image(image):
    resized = cv2.resize(np.asarray(image), (256, 256), interpolation=cv2.INTER_AREA)
    image_array = resized.astype(np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)
