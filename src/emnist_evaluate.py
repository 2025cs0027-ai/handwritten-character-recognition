
import tensorflow as tf
import tensorflow_datasets as tfds

# Load the trained EMNIST model
model = tf.keras.models.load_model(
    "models/emnist_byclass_model.keras"
)

# Load the test dataset
ds_test, info = tfds.load(
    "emnist/byclass",
    split="test",
    as_supervised=True,
    with_info=True
)

# Apply the same preprocessing used during training
def preprocess_image(image, label):
    image = tf.transpose(image, perm=[1, 0, 2])
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

ds_test = ds_test.map(preprocess_image)
ds_test = ds_test.batch(64).prefetch(1)

# Evaluate the model
test_loss, test_accuracy = model.evaluate(ds_test)

print("\nEMNIST MODEL EVALUATION")
print("-----------------------")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
