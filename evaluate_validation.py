import tensorflow as tf
import pandas as pd
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

# ==============================
# 1. LOAD VALIDATION DATA
# ==============================

df = pd.read_csv("validation.csv")

print("Validation images:", len(df))


# ==============================
# 2. LOAD BEST MODEL
# ==============================

model = tf.keras.models.load_model(
    "models/best_model.keras"
)


# ==============================
# 3. PREPROCESS IMAGES
# ==============================

def preprocess_image(image_path):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [224, 224])
    image = tf.cast(image, tf.float32)

    return image


# ==============================
# 4. CREATE DATASET
# ==============================

dataset = tf.data.Dataset.from_tensor_slices(
    df["image_path"].values
)

dataset = dataset.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

dataset = dataset.batch(32)
dataset = dataset.prefetch(tf.data.AUTOTUNE)


# ==============================
# 5. PREDICTIONS
# ==============================

probabilities = model.predict(dataset)

predictions = (probabilities.flatten() >= 0.5).astype(int)

actual = df["label"].values


# ==============================
# 6. EVALUATION
# ==============================

accuracy = accuracy_score(actual, predictions)

cm = confusion_matrix(
    actual,
    predictions,
    labels=[0, 1]
)

print("\n========== VALIDATION RESULTS ==========")

print("Accuracy:", accuracy)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

print(
    classification_report(
        actual,
        predictions,
        labels=[0, 1],
        target_names=["Authentic", "Forged"],
        digits=4
    )
)

print("\n========================================")