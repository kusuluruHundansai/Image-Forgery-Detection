import tensorflow as tf
import pandas as pd
import os

# ==============================
# 1. LOAD DATA
# ==============================

train_df = pd.read_csv("train.csv")
val_df = pd.read_csv("validation.csv")

print("Training images:", len(train_df))
print("Validation images:", len(val_df))


# ==============================
# 2. PREPROCESSING
# ==============================

def preprocess_image(image_path, label):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [224, 224])
    image = tf.cast(image, tf.float32)
    return image, label


# ==============================
# 3. TRAIN DATASET
# ==============================

train_dataset = tf.data.Dataset.from_tensor_slices(
    (train_df["image_path"].values,
     train_df["label"].values.astype("int32"))
)

train_dataset = train_dataset.shuffle(
    len(train_df),
    seed=42,
    reshuffle_each_iteration=True
)

train_dataset = train_dataset.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

train_dataset = train_dataset.batch(32)
train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)


# ==============================
# 4. VALIDATION DATASET
# ==============================

val_dataset = tf.data.Dataset.from_tensor_slices(
    (val_df["image_path"].values,
     val_df["label"].values.astype("int32"))
)

val_dataset = val_dataset.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

val_dataset = val_dataset.batch(32)
val_dataset = val_dataset.prefetch(tf.data.AUTOTUNE)


# ==============================
# 5. LOAD CLASS-WEIGHTED MODEL
# ==============================

model = tf.keras.models.load_model(
    "models/best_model.keras"
)

# Locate EfficientNetB0
base_model = model.get_layer("efficientnetb0")


# ==============================
# 6. UNFREEZE SELECTED LAYERS
# ==============================

base_model.trainable = True

# Freeze all but the last 30 layers
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep Batch Normalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False


print("\nTrainable layers in EfficientNetB0:")

for layer in base_model.layers[-30:]:
    print(layer.name, layer.trainable)


# ==============================
# 7. COMPILE MODEL
# ==============================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


# ==============================
# 8. CALLBACKS
# ==============================

os.makedirs("models", exist_ok=True)

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        "models/fine_tuned_best.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        verbose=1
    )
]


# ==============================
# 9. FINE-TUNE
# ==============================

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=8,
    class_weight={
        0: 0.778,
        1: 1.403
    },
    callbacks=callbacks
)


# ==============================
# 10. SAVE MODEL
# ==============================

model.save("models/fine_tuned_final.keras")

print("\n================================")
print("FINE-TUNING COMPLETED!")
print("Best model: models/fine_tuned_best.keras")
print("Final model: models/fine_tuned_final.keras")
print("================================")