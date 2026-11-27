
import os
import tensorflow as tf
import numpy as np

# ==========================================
# CONFIGURATION
# ==========================================

SEARCH_DIRS = ["models", "results"]

CLASS_NAMES = [
    "DEMODICOSIS",
    "DERMATITIS",
    "DERMATOFITOSIS",
    "HEALTHY"
]

# Jika sudah tahu lokasi model, isi MODEL_PATH.
# Kosongkan agar script mencari otomatis.
MODEL_PATH = r"models\classification\best_model.keras"

# ==========================================
# FIND MODEL
# ==========================================

def find_models():
    candidates = []

    for search_dir in SEARCH_DIRS:
        if not os.path.isdir(search_dir):
            continue

        for root, dirs, files in os.walk(search_dir):
            dirs[:] = [
                d for d in dirs
                if "unet" not in d.lower()
                and "segmentation" not in d.lower()
            ]

            for file in files:
                lower = file.lower()

                if not lower.endswith((".keras", ".h5")):
                    continue

                if "unet" in lower:
                    continue

                path = os.path.join(root, file)
                candidates.append(path)

    return candidates


# ==========================================
# SELECT MODEL
# ==========================================

if MODEL_PATH:
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}")
else:
    candidates = find_models()

    print("\nMODEL CANDIDATES")
    print("=" * 60)

    for index, path in enumerate(candidates, 1):
        print(f"{index}. {path}")

    if len(candidates) == 0:
        raise FileNotFoundError(
            "Tidak ditemukan model .keras atau .h5 di models/results."
        )

    if len(candidates) > 1:
        raise RuntimeError(
            "\nDitemukan beberapa model. Isi MODEL_PATH dengan "
            "lokasi MobileNetV3 terbaik agar tidak salah memilih."
        )

    MODEL_PATH = candidates[0]

# ==========================================
# LOAD MODEL
# ==========================================

print("\nLoading model:", MODEL_PATH)

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# ==========================================
# FILE INFORMATION
# ==========================================

print("\n" + "=" * 60)
print("MOBILENETV3 MODEL INFORMATION")
print("=" * 60)

print("Model path :", MODEL_PATH)
print("Model name :", model.name)
print("File size  :", f"{os.path.getsize(MODEL_PATH) / (1024**2):.2f} MB")

# ==========================================
# INPUT / OUTPUT
# ==========================================

print("\n" + "=" * 60)
print("INPUT / OUTPUT INFORMATION")
print("=" * 60)

print("Input shape  :", model.input_shape)
print("Output shape :", model.output_shape)
print("Classes      :", CLASS_NAMES)

# ==========================================
# ARCHITECTURE
# ==========================================

print("\n" + "=" * 60)
print("MODEL ARCHITECTURE")
print("=" * 60)

model.summary()

# ==========================================
# PARAMETERS
# ==========================================

total_params = model.count_params()

trainable_params = sum(
    np.prod(weight.shape)
    for weight in model.trainable_weights
)

non_trainable_params = sum(
    np.prod(weight.shape)
    for weight in model.non_trainable_weights
)

print("\n" + "=" * 60)
print("PARAMETER INFORMATION")
print("=" * 60)

print(f"Total parameters         : {total_params:,}")
print(f"Trainable parameters     : {int(trainable_params):,}")
print(f"Non-trainable parameters : {int(non_trainable_params):,}")

# ==========================================
# LAYER INFORMATION
# ==========================================

print("\n" + "=" * 60)
print("LAYER INFORMATION")
print("=" * 60)

for index, layer in enumerate(model.layers):
    print(
        f"{index + 1:3}. "
        f"{layer.name:35} "
        f"{layer.__class__.__name__:20} "
        f"Parameters: {layer.count_params():,}"
    )

# ==========================================
# GPU INFORMATION
# ==========================================

print("\n" + "=" * 60)
print("ENVIRONMENT INFORMATION")
print("=" * 60)

print("TensorFlow version:", tf.__version__)
print("Available GPUs:", tf.config.list_physical_devices("GPU"))

# ==========================================
# PREVIOUS EVALUATION
# ==========================================

print("\n" + "=" * 60)
print("PREVIOUS MOBILENETV3 TEST RESULTS")
print("=" * 60)

print("Macro F1-score : 0.9076 (90.76%)")
print("ROC-AUC        : 0.9873 (98.73%)")

print("\n" + "=" * 60)
print("INSPECTION COMPLETED")
print("=" * 60)
