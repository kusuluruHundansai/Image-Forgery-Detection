import tensorflow as tf
import pandas as pd

df = pd.read_csv("train.csv")

image_paths = df["image_path"].values
labels = df["label"].values.astype("int32")

dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))

def preprocess_image(image_path, label):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [224, 224])
    image = tf.cast(image, tf.float32)
    return image, label

# Shuffle the training data
dataset = dataset.shuffle(
    buffer_size=len(df),
    seed=42,
    reshuffle_each_iteration=True
)

# Preprocess images
dataset = dataset.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

# Create batches
dataset = dataset.batch(32)

# Prefetch
dataset = dataset.prefetch(tf.data.AUTOTUNE)

# Test
for images, labels_batch in dataset.take(1):
    print("========== SHUFFLED PIPELINE ==========")
    print("Batch image shape:", images.shape)
    print("Batch labels shape:", labels_batch.shape)
    print("Labels in batch:", labels_batch.numpy())
    print("Authentic in batch:", tf.reduce_sum(
        tf.cast(labels_batch == 0, tf.int32)
    ).numpy())
    print("Forged in batch:", tf.reduce_sum(
        tf.cast(labels_batch == 1, tf.int32)
    ).numpy())
    print("Pipeline working successfully!")