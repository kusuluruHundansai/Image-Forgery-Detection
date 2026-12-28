
import pandas as pd
import numpy as np
import os
from PIL import Image
import matplotlib.pyplot as plt

# Read test dataset
test_df = pd.read_csv("test.csv")

# Get the same test image used by Grad-CAM
image_path = test_df.iloc[0]["image_path"]

# Load original image
original = Image.open(image_path).convert("RGB")

# Load saved Grad-CAM heatmap
filename = os.path.basename(image_path)

heatmap_path = f"visualizations/gradcam/{filename}_heatmap.png"

heatmap = Image.open(heatmap_path).convert("L")

# Resize heatmap to original image dimensions
heatmap = heatmap.resize(original.size, Image.Resampling.BILINEAR)

heatmap_array = np.array(heatmap) / 255.0

# Create colored heatmap
colored_heatmap = plt.get_cmap("jet")(heatmap_array)[:, :, :3]

# Convert original image to array
original_array = np.array(original) / 255.0

# Overlay heatmap
overlay = 0.6 * original_array + 0.4 * colored_heatmap

overlay = np.clip(overlay, 0, 1)

# Convert overlay into image
overlay_image = Image.fromarray(
    (overlay * 255).astype(np.uint8)
)

# Save overlay
overlay_image.save(
    f"visualizations/gradcam/{filename}_overlay.jpg"
)

print("Original image:", image_path)
print("Overlay saved successfully!")
print("Saved in visualizations/gradcam")
