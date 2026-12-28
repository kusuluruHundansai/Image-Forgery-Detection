import tensorflow as tf
import pandas as pd
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

# Load reserved test dataset
test_df = pd.read_csv("test.csv")

print("Test images:", len(test_df))

# Preprocessing
def preprocess_image(image_path, label):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [224, 224])
    image = tf.cast(image, tf.float32)
    return image, label

# Build test pipeline
test_dataset = tf.data.Dataset.from_tensor_slices(
    (
        test_df["image_path"].values,
        test_df["label"].values.astype("int32")
    )
)

test_dataset = test_dataset.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_dataset = test_dataset.batch(32)
test_dataset = test_dataset.prefetch(tf.data.AUTOTUNE)

# Load selected fine-tuned model
model = tf.keras.models.load_model(
    "models/fine_tuned_best.keras"
)

# Predict probabilities
probabilities = model.predict(test_dataset).flatten()

# Use selected threshold
threshold = 0.50
predictions = (probabilities >= threshold).astype(int)

actual = test_df["label"].values

# Results
print("\nFINAL TEST CONFUSION MATRIX")
print(confusion_matrix(actual, predictions))

print("\nFINAL TEST CLASSIFICATION REPORT")
print(classification_report(
    actual,
    predictions,
    target_names=["Authentic", "Forged"],
    digits=4
))

print("\nFINAL TEST ACCURACY")
print(accuracy_score(actual, predictions))

# Save predictions
results = test_df.copy()
results["probability_forged"] = probabilities
results["predicted_label"] = predictions

results.to_csv(
    "results/final_test_predictions.csv",
    index=False
)

print("\nTest predictions saved to:")
print("results/final_test_predictions.csv")