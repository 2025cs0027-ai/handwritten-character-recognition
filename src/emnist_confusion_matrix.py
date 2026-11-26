
import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Load trained model
model = tf.keras.models.load_model(
    "models/emnist_byclass_model.keras"
)

# Load test dataset
ds_test = tfds.load(
    "emnist/byclass",
    split="test",
    as_supervised=True
)

# Preprocessing
def preprocess_image(image, label):
    image = tf.transpose(image, perm=[1, 0, 2])
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

ds_test = ds_test.map(preprocess_image)
ds_test = ds_test.batch(64).prefetch(1)

# Collect actual and predicted labels
y_true = []
y_pred = []

for images, labels in ds_test:
    predictions = model.predict(images, verbose=0)

    predicted_labels = np.argmax(predictions, axis=1)

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_labels)


# Create normalized confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(62),
    normalize="true"
)

characters = list(
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
)


# Character labels
characters = list(
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
)

# Calculate accuracy for each character
class_accuracy = np.diag(cm)

# Get the 10 characters with lowest accuracy
worst_classes = np.argsort(class_accuracy)[:10]

print("\n10 CHARACTERS WITH LOWEST ACCURACY")
print("----------------------------------")

for index in worst_classes:
    print(
        f"Character: {characters[index]} | "
        f"Accuracy: {class_accuracy[index] * 100:.2f}%"
    )

# Find the most common incorrect predictions
raw_cm = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(62)
)

np.fill_diagonal(raw_cm, 0)

# Get the 10 largest confusion counts
top_errors = np.argsort(raw_cm.flatten())[-10:][::-1]

print("\nTOP 10 CHARACTER CONFUSIONS")
print("----------------------------")

for error in top_errors:
    actual, predicted = np.unravel_index(error, raw_cm.shape)

    print(
        f"Actual: {characters[actual]} | "
        f"Predicted: {characters[predicted]} | "
        f"Count: {raw_cm[actual, predicted]}"
    )


# Display confusion matrix
fig, ax = plt.subplots(figsize=(18, 16))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=characters
)

disp.plot(
    cmap="Blues",
    xticks_rotation=90,
    include_values=False,
    ax=ax
)

ax.set_title("Normalized EMNIST ByClass Confusion Matrix")
ax.tick_params(axis="both", labelsize=7)

plt.tight_layout()

plt.savefig(
    "outputs/plots/emnist_confusion_matrix.png",
    dpi=200
)

plt.show()

print("Normalized confusion matrix saved successfully!")
