import tensorflow as tf

# Load pretrained EfficientNetB0
base_model = tf.keras.applications.EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained layers
base_model.trainable = False

# Build our classification model
inputs = tf.keras.Input(shape=(224, 224, 3))

features = base_model(inputs, training=False)

# Global average pooling
x = tf.keras.layers.GlobalAveragePooling2D()(features)

# Dropout to reduce overfitting
x = tf.keras.layers.Dropout(0.3)(x)

# Binary classification output
outputs = tf.keras.layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = tf.keras.Model(inputs, outputs)

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Display model
print("========== EFFICIENTNETB0 MODEL ==========")
model.summary()

print("\nModel created successfully!")