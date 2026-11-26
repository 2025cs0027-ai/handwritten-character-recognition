
import base64
import io
from pathlib import Path

import numpy as np
import tensorflow as tf

from flask import Flask, request, jsonify, send_from_directory
from PIL import Image, ImageOps


# ---------------------------------
# PROJECT PATHS
# ---------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
MODEL_DIR = ROOT_DIR / "models"

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR),
    static_url_path=""
)


# ---------------------------------
# LOAD TRAINED MODELS
# ---------------------------------

digit_model = tf.keras.models.load_model(
    MODEL_DIR / "handwritten_digit_model.keras"
)

character_model = tf.keras.models.load_model(
    MODEL_DIR / "emnist_byclass_model.keras"
)


# ---------------------------------
# DIGIT PREPROCESSING
# Preserved from your Streamlit app
# ---------------------------------

def preprocess_image(image):

    image = ImageOps.grayscale(image)
    image_array = np.array(image)

    if image_array.mean() > 127:
        image_array = 255 - image_array

    binary_image = image_array > 30
    coordinates = np.argwhere(binary_image)

    if len(coordinates) == 0:
        raise ValueError("No handwritten digit detected.")

    y_min, x_min = coordinates.min(axis=0)
    y_max, x_max = coordinates.max(axis=0)

    cropped = image_array[
        y_min:y_max + 1,
        x_min:x_max + 1
    ]

    digit_image = Image.fromarray(cropped)
    digit_image.thumbnail((20, 20), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (28, 28), 0)

    x_position = (28 - digit_image.width) // 2
    y_position = (28 - digit_image.height) // 2

    canvas.paste(digit_image, (x_position, y_position))

    processed_image = np.array(canvas)
    processed_image = processed_image.astype("float32") / 255.0
    processed_image = processed_image.reshape(1, 28, 28, 1)

    return processed_image, canvas


# ---------------------------------
# EMNIST CHARACTER PREPROCESSING
# Preserved from your Streamlit app
# ---------------------------------

def preprocess_character_image(image):

    image = ImageOps.grayscale(image)
    image_array = np.array(image)

    if image_array.mean() > 127:
        image_array = 255 - image_array

    binary_image = image_array > 30
    coordinates = np.argwhere(binary_image)

    if len(coordinates) == 0:
        raise ValueError("No handwritten character detected.")

    y_min, x_min = coordinates.min(axis=0)
    y_max, x_max = coordinates.max(axis=0)

    cropped = image_array[
        y_min:y_max + 1,
        x_min:x_max + 1
    ]

    character_image = Image.fromarray(cropped)

    character_image.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    canvas = Image.new("L", (28, 28), 0)

    x_position = (28 - character_image.width) // 2
    y_position = (28 - character_image.height) // 2

    canvas.paste(character_image, (x_position, y_position))

    processed_image = np.array(canvas)
    processed_image = processed_image.astype("float32") / 255.0
    processed_image = processed_image.reshape(1, 28, 28, 1)

    return processed_image, canvas


# ---------------------------------
# CONVERT PREDICTION TO CHARACTER
# ---------------------------------

def get_character(label):

    if label < 10:
        return str(label)

    elif label < 36:
        return chr(label - 10 + ord("A"))

    else:
        return chr(label - 36 + ord("a"))


# ---------------------------------
# SERVE FRONTEND
# ---------------------------------

@app.route("/")
def home():
    return send_from_directory(FRONTEND_DIR, "index.html")


# ---------------------------------
# PREDICTION API
# ---------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        if not data or "image" not in data:
            return jsonify({"error": "No image received."}), 400

        mode = data.get("mode")

        if mode not in ["digit", "character"]:
            return jsonify({"error": "Invalid recognition mode."}), 400

        image_data = data["image"].split(",", 1)[-1]
        image_bytes = base64.b64decode(image_data)

        image = Image.open(io.BytesIO(image_bytes))

        if mode == "digit":

            processed_image, preview_image = preprocess_image(image)

            prediction = digit_model.predict(
                processed_image,
                verbose=0
            )

            labels = [str(i) for i in range(10)]

        else:

            processed_image, preview_image = preprocess_character_image(image)

            prediction = character_model.predict(
                processed_image,
                verbose=0
            )

            labels = list(
                "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
            )

        predicted_label = int(np.argmax(prediction[0]))
        predicted_character = labels[predicted_label]

        confidence = float(
            np.max(prediction[0]) * 100
        )

        return jsonify({
            "prediction": predicted_character,
            "confidence": confidence,
            "probabilities": {
                label: float(probability * 100)
                for label, probability in zip(labels, prediction[0])
            }
        })

    except ValueError as error:

        return jsonify({"error": str(error)}), 400

    except Exception as error:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Recognition failed. Check the backend terminal."
        }), 500


# ---------------------------------
# RUN SERVER
# ---------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
