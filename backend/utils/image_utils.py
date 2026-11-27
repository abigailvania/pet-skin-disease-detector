import io
import numpy as np
from PIL import Image

def load_image(file_bytes: bytes):
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    return image

def preprocess_classification_image(image):
    image = image.resize((224, 224))
    image_array = np.array(image).astype(np.float32) / 255.0
    image_array = np.expand_dims(image_array, axi=0)
    return image_array

def preprocess_segmentation_image(image):
    image = image.resize((256, 256))
    image_array = np.array(image).astype(np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)