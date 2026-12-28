import tensorflow as tf
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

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

# Load fine-tuned model
model = tf.keras.models.load_model(
    "models/fine_tuned_best.keras"
)

# Get prediction probabilities
probabilities = model.predict(val_dataset).flatten()

actual = val_df["label"].values

# Test different thresholds
thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

print("\nTHRESHOLD ANALYSIS - FINE-TUNED MODEL")
print("-" * 75)
print(f"{'Threshold':<12}{'Accuracy':<12}{'Precision':<12}{'Recall':<12}{'F1':<12}")
print("-" * 75)

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    accuracy = accuracy_score(actual, predictions)
    precision = precision_score(actual, predictions, zero_division=0)
    recall = recall_score(actual, predictions, zero_division=0)
    f1 = f1_score(actual, predictions, zero_division=0)

    print(
        f"{threshold:<12}"
        f"{accuracy:<12.4f}"
        f"{precision:<12.4f}"
        f"{recall:<12.4f}"
        f"{f1:<12.4f}"
    )

print("-" * 75)