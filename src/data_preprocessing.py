
import tensorflow as tf

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Display original pixel values
print("Original pixel minimum:", x_train.min())
print("Original pixel maximum:", x_train.max())

# Normalize pixel values
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Reshape images to include the channel dimension
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# Display preprocessed information
print("\nAfter preprocessing:")

print("Training images shape:", x_train.shape)
print("Testing images shape:", x_test.shape)

print("Normalized pixel minimum:", x_train.min())
print("Normalized pixel maximum:", x_train.max())
