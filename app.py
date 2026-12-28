import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2

# Page configuration
st.set_page_config(
    page_title="Image Forgery Detection",
    page_icon="🔍",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/fine_tuned_best.keras")

model = load_model()

# Extract EfficientNetB0
base_model = model.get_layer("efficientnetb0")
conv_layer = base_model.get_layer("top_activation")

# Create feature extractor
feature_model = tf.keras.Model(
    inputs=base_model.input,
    outputs=conv_layer.output
)

# Reuse classifier layers
pool_layer = model.layers[2]
dropout_layer = model.layers[3]
dense_layer = model.layers[4]

# Grad-CAM function
def generate_gradcam(image):

    resized_image = image.resize((224, 224))

    img_array = np.array(resized_image).astype("float32")
    img_array = np.expand_dims(img_array, axis=0)

    img_tensor = tf.convert_to_tensor(img_array)

    with tf.GradientTape() as tape:

        feature_maps = feature_model(img_tensor, training=False)

        tape.watch(feature_maps)

        pooled = pool_layer(feature_maps)
        dropped = dropout_layer(pooled, training=False)
        prediction = dense_layer(dropped)

    gradients = tape.gradient(prediction, feature_maps)

    weights = tf.reduce_mean(gradients, axis=(1, 2))

    heatmap = tf.reduce_sum(
        feature_maps * weights[:, tf.newaxis, tf.newaxis, :],
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap[0]

    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy(), float(prediction.numpy()[0][0])


# Create overlay
def create_overlay(image, heatmap):

    heatmap_image = Image.fromarray(
        np.uint8(heatmap * 255)
    )

    heatmap_image = heatmap_image.resize(image.size)

    heatmap_array = np.array(heatmap_image)

    colored_heatmap = cv2.applyColorMap(
        heatmap_array,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    original_array = np.array(image.convert("RGB"))

    overlay = cv2.addWeighted(
        original_array,
        0.6,
        colored_heatmap,
        0.4,
        0
    )

    return overlay


# Interface
st.title("🔍 Image Forgery Detection System")
st.subheader("AI-Powered Image Authenticity Analysis")

st.write(
    "Upload an image to analyze whether it is authentic or potentially forged "
    "using a deep learning model."
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload an image for analysis",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")

    st.image(
        image,
        caption="Original Uploaded Image",
        use_container_width=True
    )

    if st.button("Analyze Image", type="primary"):

        with st.spinner("Analyzing image..."):

            heatmap, prediction = generate_gradcam(image)

            overlay = create_overlay(image, heatmap)

        st.divider()

        st.subheader("Analysis Result")

        if prediction >= 0.5:

            st.error("🚨 Potential Forged Image Detected")

        else:

            st.success("✅ Authentic Image Predicted")

        st.metric(
            "Forged Probability",
            f"{prediction * 100:.2f}%"
        )

        st.divider()

        st.subheader("Grad-CAM Visualization")

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                image,
                caption="Original Image",
                use_container_width=True
            )

        with col2:

            st.image(
                overlay,
                caption="Grad-CAM Heatmap Overlay",
                use_container_width=True
            )

        st.info(
            "Grad-CAM highlights image regions that influenced the model's "
            "prediction. These regions are not necessarily the exact forged pixels."
        )

else:

    st.info("Please upload a JPG, JPEG, or PNG image to get started.")

st.divider()

st.caption("Image Forgery Detection | EfficientNetB0 | MICC-F2000")