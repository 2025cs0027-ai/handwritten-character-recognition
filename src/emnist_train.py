
import tensorflow as tf
import tensorflow_datasets as tfds

from src.emnist_model import build_emnist_model

# Load the EMNIST ByClass dataset
(ds_train, ds_test), info = tfds.load(
    "emnist/byclass",
    split=["train", "test"],
    as_supervised=True,
    with_info=True
)

# Preprocess images
def preprocess_image(image, label):
    image = tf.transpose(image, perm=[1, 0, 2])
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

ds_train = ds_train.map(preprocess_image)
ds_test = ds_test.map(preprocess_image)

# Prepare batches
BATCH_SIZE = 64

ds_train = ds_train.batch(BATCH_SIZE).prefetch(1)
ds_test = ds_test.batch(BATCH_SIZE).prefetch(1)

# Build the model
model = build_emnist_model()

# Configure the model for training
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train the model
history = model.fit(
    ds_train,
    epochs=5,
    validation_data=ds_test
)

# Save the trained model
model.save("models/emnist_byclass_model.keras")

print("\nTraining completed!")
print("Model saved successfully!")
