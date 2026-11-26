
import tensorflow as tf

# 1. Load the MNIST testing dataset
(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# 2. Normalize the testing images
x_test = x_test.astype("float32") / 255.0

# 3. Reshape the testing images
x_test = x_test.reshape(-1, 28, 28, 1)

# 4. Load our trained CNN model
model = tf.keras.models.load_model(
    "models/handwritten_digit_model.keras"
)

# 5. Evaluate the model
test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test
)

# 6. Display results
print("\nModel Evaluation Results")
print("------------------------")
print("Test Accuracy:", test_accuracy * 100, "%")
print("Test Loss:", test_loss)
