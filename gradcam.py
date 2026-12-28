
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
import os

# Load trained model
model = tf.keras.models.load_model("models/fine_tuned_best.keras")

# Extract EfficientNetB0
base_model = model.get_layer("efficientnetb0")

# Get the final feature map layer inside EfficientNetB0
conv_layer = base_model.get_layer("top_activation")

# Create a feature extractor
feature_model = tf.keras.Model(
    inputs=base_model.input,
    outputs=conv_layer.output
)

# Reuse the trained classifier layers
pool_layer = model.layers[2]
dropout_layer = model.layers[3]
dense_layer = model.layers[4]


def generate_gradcam(image_path):

    # Load and resize image
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    img_array = np.array(image).astype("float32")
    img_array = np.expand_dims(img_array, axis=0)

    img_tensor = tf.convert_to_tensor(img_array)

    # Calculate gradients
    with tf.GradientTape() as tape:

        feature_maps = feature_model(img_tensor, training=False)

        tape.watch(feature_maps)

        pooled = pool_layer(feature_maps)
        dropped = dropout_layer(pooled, training=False)
        prediction = dense_layer(dropped)

    gradients = tape.gradient(prediction, feature_maps)

    # Average gradients across spatial dimensions
    weights = tf.reduce_mean(gradients, axis=(1, 2))

    # Generate heatmap
    heatmap = tf.reduce_sum(
        feature_maps * weights[:, tf.newaxis, tf.newaxis, :],
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap[0]

    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    heatmap = heatmap.numpy()

    # Get prediction
    probability = float(prediction.numpy()[0][0])

    label = "FORGED" if probability >= 0.5 else "AUTHENTIC"

    print("\nPrediction:", label)
    print("Forged probability:", round(probability, 4))

    # Save heatmap
    os.makedirs("visualizations/gradcam", exist_ok=True)

    heatmap_image = Image.fromarray(
        np.uint8(heatmap * 255)
    )

    filename = os.path.basename(image_path)

    heatmap_image.save(
        f"visualizations/gradcam/{filename}_heatmap.png"
    )

    print("Heatmap saved successfully!")


# Test on one image
test_df = pd.read_csv("test.csv")

image_path = test_df.iloc[0]["image_path"]

print("Testing image:", image_path)

generate_gradcam(image_path)
