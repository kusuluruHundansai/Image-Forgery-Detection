import tensorflow as tf
import pandas as pd
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

# Load validation dataset
val_df = pd.read_csv("validation.csv")

def preprocess_image(image_path, label):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [224, 224])
    image = tf.cast(image, tf.float32)
    return image, label

val_dataset = tf.data.Dataset.from_tensor_slices(
    (
        val_df["image_path"].values,
        val_df["label"].values.astype("int32")
    )
)

val_dataset = val_dataset.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

val_dataset = val_dataset.batch(32)
val_dataset = val_dataset.prefetch(tf.data.AUTOTUNE)

# Load fine-tuned best model
model = tf.keras.models.load_model(
    "models/fine_tuned_best.keras"
)

# Predict probabilities
probabilities = model.predict(val_dataset)

# Convert probabilities to binary labels
predictions = (probabilities.flatten() >= 0.5).astype(int)

actual = val_df["label"].values

# Metrics
print("\nCONFUSION MATRIX")
print(confusion_matrix(actual, predictions))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    actual,
    predictions,
    target_names=["Authentic", "Forged"],
    digits=4
))

print("\nACCURACY")
print(accuracy_score(actual, predictions))