
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Load the trained EMNIST model
model = tf.keras.models.load_model(
    "models/emnist_byclass_model.keras"
)

print("EMNIST model loaded successfully!")


def preprocess_character(image_path):

    # Open the image
    image = Image.open(image_path)

    # Convert to grayscale
    image = image.convert("L")

    # Resize to 28 x 28
    image = image.resize((28, 28))

    # Convert image into a NumPy array
    image = np.array(image)

    # Normalize pixel values
    image = image.astype("float32") / 255.0

    # Add channel dimension
    image = np.expand_dims(image, axis=-1)

    # Add batch dimension
    image = np.expand_dims(image, axis=0)

    return image


def predict_character(image_path):

    # Preprocess the uploaded image
    processed_image = preprocess_character(image_path)

    # Make prediction
    predictions = model.predict(processed_image, verbose=0)

    # Get the class with the highest probability
    predicted_label = np.argmax(predictions[0])

    # Get prediction confidence
    confidence = np.max(predictions[0]) * 100

    # Convert numerical label into a character
    if predicted_label < 10:
        character = str(predicted_label)

    elif predicted_label < 36:
        character = chr(predicted_label - 10 + ord("A"))

    else:
        character = chr(predicted_label - 36 + ord("a"))

    print("\nCHARACTER PREDICTION")
    print("--------------------")
    print("Predicted character:", character)
    print(f"Confidence: {confidence:.2f}%")

    return character, confidence

if __name__ == "__main__":

    image_path = "test_character.png"

    predict_character(image_path)