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
# 2. IMAGE PREPROCESSING
# ==============================

def preprocess_image(image_path, label):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [224, 224])
    image = tf.cast(image, tf.float32)

    return image, label


# ==============================
# 3. BUILD TRAIN PIPELINE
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
# 4. BUILD VALIDATION PIPELINE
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
# 5. CREATE MODEL
# ==============================

base_model = tf.keras.applications.EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))

features = base_model(inputs, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(features)

x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = tf.keras.Model(inputs, outputs)


# ==============================
# 6. COMPILE MODEL
# ==============================

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


# ==============================
# 7. CALLBACKS
# ==============================

os.makedirs("models", exist_ok=True)

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        "models/best_model.keras",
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
# 8. TRAIN MODEL
# ==============================

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=15,
    class_weight={
        0: 0.778,
        1: 1.403
    },
    callbacks=callbacks
)

# ==============================
# 9. SAVE FINAL MODEL
# ==============================

model.save("models/final_model.keras")

print("\n================================")
print("TRAINING COMPLETED SUCCESSFULLY!")
print("Best model: models/best_model.keras")
print("Final model: models/final_model.keras")
print("================================")