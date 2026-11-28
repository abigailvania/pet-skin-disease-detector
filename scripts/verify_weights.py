"""Run from the project root with python -m scripts.verify_weights."""
from collections import Counter

import numpy as np

from backend.config import BASE_DIR
from backend.services.model_service import ModelService
from backend.utils.image_utils import (
    load_image, preprocess_classification_image, preprocess_segmentation_image,
)


def main():
    models = ModelService()
    image = load_image((BASE_DIR / "pet_0591.jpg").read_bytes())
    print("Image (width, height):", image.size)
    for name, model, inputs in (
        ("Classifier", models.classification_model, preprocess_classification_image(image)),
        ("U-Net", models.segmentation_model, preprocess_segmentation_image(image)),
    ):
        print(name, model.input_shape, "->", model.output_shape)
        print("Layers:", dict(Counter(type(layer).__name__ for layer in model.layers)))
        output = model(inputs, training=False).numpy()
        assert tuple(inputs.shape[1:]) == model.input_shape[1:]
        assert np.isfinite(output).all() and output.min() >= 0 and output.max() <= 1
        print("Input range:", float(np.min(inputs)), float(np.max(inputs)))
        if name == "Classifier":
            assert np.isclose(output.sum(), 1)
            print("Probabilities:", dict(zip(models.class_names, output[0].tolist(), strict=True)))
        else:
            assert output.shape == (1, 256, 256, 1)
            print("Mask range:", float(output.min()), float(output.max()))
            print("Foreground pixels:", int((output >= 0.5).sum()), "/", output.size)

    detector = models.detection_model
    print("YOLO layers:", [type(layer).__name__ for layer in detector.model.model])
    def report_shape(module, args):
        print("YOLO input:", tuple(args[0].shape))
    hook = detector.model.register_forward_pre_hook(report_shape)
    try:
        prediction = detector.predict(image, imgsz=640, conf=0.25, device="cpu", verbose=False)[0]
    finally:
        hook.remove()
    print("YOLO classes:", prediction.names)
    print("YOLO boxes (xyxy, confidence, class):", prediction.boxes.data.shape, prediction.boxes.data.tolist())


if __name__ == "__main__":
    main()
