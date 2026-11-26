
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
from collections import deque


# ---------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Handwritten Recognition System",
    page_icon="✍️",
    layout="centered"
)

st.title("✍️ Handwritten Recognition System")

st.write(
    "Recognize handwritten digits and alphabets "
    "using deep learning."
)

# Choose recognition mode
recognition_mode = st.radio(
    "Select Recognition Mode",
    ["Digit Recognition", "Character Recognition"]
)



# ---------------------------------
# 2. LOAD TRAINED MODELS
# ---------------------------------

@st.cache_resource
def load_digit_model():
    return tf.keras.models.load_model(
        "models/handwritten_digit_model.keras"
    )


@st.cache_resource
def load_character_model():
    return tf.keras.models.load_model(
        "models/emnist_byclass_model.keras"
    )


digit_model = load_digit_model()
character_model = load_character_model()


# ---------------------------------
# 3. IMAGE PREPROCESSING
# ---------------------------------

def preprocess_image(image):

    # Convert uploaded image to grayscale
    image = ImageOps.grayscale(image)

    # Convert image into a NumPy array
    image_array = np.array(image)

    # Automatically detect whether the background is light
    if image_array.mean() > 127:
        image_array = 255 - image_array

    # Apply threshold to separate digit from background
    binary_image = image_array > 30

    # Find coordinates of pixels belonging to the digit
    coordinates = np.argwhere(binary_image)

    if len(coordinates) == 0:
        raise ValueError("No handwritten digit detected.")

    # Find the bounding box
    y_min, x_min = coordinates.min(axis=0)
    y_max, x_max = coordinates.max(axis=0)

    # Crop the digit
    cropped = image_array[
        y_min:y_max + 1,
        x_min:x_max + 1
    ]

    # Convert cropped image into PIL format
    digit_image = Image.fromarray(cropped)

    # Preserve proportions and resize within 20x20
    digit_image.thumbnail((20, 20), Image.Resampling.LANCZOS)

    # Create a 28x28 black canvas
    canvas = Image.new("L", (28, 28), 0)

    # Calculate position to center the digit
    x_position = (28 - digit_image.width) // 2
    y_position = (28 - digit_image.height) // 2

    # Paste digit in the center
    canvas.paste(digit_image, (x_position, y_position))

    # Convert to NumPy array
    processed_image = np.array(canvas)

    # Normalize pixel values
    processed_image = processed_image.astype("float32") / 255.0

    # Reshape for CNN input
    processed_image = processed_image.reshape(1, 28, 28, 1)

    return processed_image, canvas


# ---------------------------------
# 4. EMNIST CHARACTER PREPROCESSING
# ---------------------------------

def preprocess_character_image(image):

    # Convert uploaded image to grayscale
    image = ImageOps.grayscale(image)

    # Convert to NumPy array
    image_array = np.array(image)

    # Invert if background is light
    if image_array.mean() > 127:
        image_array = 255 - image_array

    # Detect character pixels
    binary_image = image_array > 30

    coordinates = np.argwhere(binary_image)

    if len(coordinates) == 0:
        raise ValueError("No handwritten character detected.")

    # Find bounding box
    y_min, x_min = coordinates.min(axis=0)
    y_max, x_max = coordinates.max(axis=0)

    # Crop character
    cropped = image_array[
        y_min:y_max + 1,
        x_min:x_max + 1
    ]

    # Convert to PIL image
    character_image = Image.fromarray(cropped)

    # Resize while preserving proportions
    character_image.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    # Create black 28x28 canvas
    canvas = Image.new("L", (28, 28), 0)

    # Center character
    x_position = (28 - character_image.width) // 2
    y_position = (28 - character_image.height) // 2

    canvas.paste(character_image, (x_position, y_position))

    # Convert to NumPy array
    processed_image = np.array(canvas)

    # Normalize
    processed_image = processed_image.astype("float32") / 255.0

    # Add channel and batch dimensions
    processed_image = processed_image.reshape(1, 28, 28, 1)

    

    return processed_image, canvas






# ---------------------------------
# 5. IMAGE UPLOAD
# ---------------------------------

uploaded_file = st.file_uploader(
    "Upload your handwritten image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.subheader("Original Image")

    st.image(
        image,
        caption="Uploaded handwritten image",
        width=250
    )

    # ---------------------------------
    # 6. PREDICTION
    # ---------------------------------

    if st.button("Recognize"):

        try:

            # DIGIT RECOGNITION
            if recognition_mode == "Digit Recognition":

                processed_image, preview_image = preprocess_image(image)

                prediction = digit_model.predict(
                    processed_image,
                    verbose=0
                )

                predicted_character = str(
                    int(np.argmax(prediction))
                )

            # CHARACTER RECOGNITION
            else:

                processed_image, preview_image = preprocess_character_image(image)

                st.subheader("EMNIST Model Input")

                st.image(
                    processed_image[0].squeeze(),
                    caption="Actual image passed to EMNIST",
                    width=200,
                    clamp=True
                )

                prediction = character_model.predict(
                    processed_image,
                    verbose=0
                )

                predicted_label = int(np.argmax(prediction[0]))

                # Convert class ID into character
                if predicted_label < 10:
                    predicted_character = str(predicted_label)

                elif predicted_label < 36:
                    predicted_character = chr(
                        predicted_label - 10 + ord("A")
                    )

                else:
                    predicted_character = chr(
                        predicted_label - 36 + ord("a")
                    )

            # Display processed image
            st.subheader("Processed Image")

            st.image(
                preview_image,
                caption="Processed 28 x 28 image",
                width=150
            )

            # Calculate confidence
            confidence = float(np.max(prediction[0])) * 100

            # Display result
            st.success(
                f"Predicted Character: {predicted_character}"
            )

            st.write(
                f"Confidence: {confidence:.2f}%"
            )

            # Display prediction probabilities
            st.subheader("Prediction Probabilities")

            probability_values = prediction[0]

            if recognition_mode == "Digit Recognition":
                labels = [str(i) for i in range(10)]
            else:
                labels = list(
                    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
                )

            for label, probability in zip(labels, probability_values):

                st.write(
                    f"{label}: {probability * 100:.2f}%"
                )

                st.progress(float(probability))

        except ValueError as error:
            st.error(str(error))
