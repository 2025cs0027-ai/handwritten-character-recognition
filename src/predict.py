
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load testing dataset
(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Preprocess images
x_test = x_test.astype("float32") / 255.0
x_test = x_test.reshape(-1, 28, 28, 1)

# Load trained model
model = tf.keras.models.load_model(
    "models/handwritten_digit_model.keras"
)

# Select 10 images
images = x_test[:10]
actual_labels = y_test[:10]

# Predict all 10 images
predictions = model.predict(images, verbose=0)

predicted_labels = np.argmax(predictions, axis=1)

# Display results
correct = 0

plt.figure(figsize=(12, 5))

for i in range(10):

    plt.subplot(2, 5, i + 1)

    plt.imshow(images[i].squeeze(), cmap="gray")

    actual = actual_labels[i]
    predicted = predicted_labels[i]

    if actual == predicted:
        correct += 1
        result = "Correct"
    else:
        result = "Wrong"

    plt.title(
        f"Actual: {actual}\nPredicted: {predicted}\n{result}"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()

print("Correct predictions:", correct, "/ 10")
print("Incorrect predictions:", 10 - correct)
