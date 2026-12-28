import tensorflow as tf
from PIL import Image
import pandas as pd

# Load training dataset
df = pd.read_csv("train.csv")

# Select first image for preprocessing test
image_path = df.iloc[0]["image_path"]

# Load image
image = Image.open(image_path).convert("RGB")

# Resize image
image = image.resize((224, 224))

# Convert image to NumPy array
image_array = tf.keras.utils.img_to_array(image)

print("========== PREPROCESSING TEST ==========")
print("Image name:", df.iloc[0]["filename"])
print("Original image format:", Image.open(image_path).format)
print("Preprocessed image shape:", image_array.shape)
print("Data type:", image_array.dtype)
print("Pixel minimum:", image_array.min())
print("Pixel maximum:", image_array.max())
print("Preprocessing test successful!")