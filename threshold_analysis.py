import tensorflow as tf
import pandas as pd
import numpy as np

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

# =========================
# 1. LOAD VALIDATION DATA
# =========================

df = pd.read_csv("validation.csv")

# =========================
# 2. LOAD MODEL
# =========================

model = tf.keras.models.load_model(
    "models/best_model.keras"
)

# =========================
# 3. PREPROCESS IMAGES
# =========================

def preprocess_image(image_path):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [224, 224])
    image = tf.cast(image, tf.float32)
    return image

# =========================
# 4. BUILD DATASET
# =========================

dataset = tf.data.Dataset.from_tensor_slices(
    df["image_path"].values
)

dataset = dataset.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

dataset = dataset.batch(32)
dataset = dataset.prefetch(tf.data.AUTOTUNE)

# =========================
# 5. GET PROBABILITIES
# =========================

probabilities = model.predict(dataset).flatten()

actual = df["label"].values

# =========================
# 6. TEST THRESHOLDS
# =========================

thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

print("\n========== THRESHOLD ANALYSIS ==========\n")

print(f"{'Threshold':<12}{'Accuracy':<12}{'Precision':<12}{'Recall':<12}{'F1':<12}")

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    accuracy = accuracy_score(actual, predictions)

    precision = precision_score(
        actual, predictions, zero_division=0
    )

    recall = recall_score(
        actual, predictions, zero_division=0
    )

    f1 = f1_score(
        actual, predictions, zero_division=0
    )

    print(
        f"{threshold:<12.2f}"
        f"{accuracy:<12.4f}"
        f"{precision:<12.4f}"
        f"{recall:<12.4f}"
        f"{f1:<12.4f}"
    )

print("\nAnalysis completed!")