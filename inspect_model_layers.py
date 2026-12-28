import tensorflow as tf

model = tf.keras.models.load_model("models/fine_tuned_best.keras")

print("\nFULL MODEL LAYERS:\n")

for i, layer in enumerate(model.layers):
    print(i, layer.name, layer.output.shape if hasattr(layer, "output") else "")