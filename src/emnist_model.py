
import tensorflow as tf
from tensorflow.keras import layers, models


def build_emnist_model():

    model = models.Sequential([

        # Input image
        layers.Input(shape=(28, 28, 1)),

        # First convolutional layer
        layers.Conv2D(
            32,
            (3, 3),
            activation="relu"
        ),

        # First pooling layer
        layers.MaxPooling2D((2, 2)),

        # Second convolutional layer
        layers.Conv2D(
            64,
            (3, 3),
            activation="relu"
        ),

        # Second pooling layer
        layers.MaxPooling2D((2, 2)),

        # Convert feature maps into a vector
        layers.Flatten(),

        # Fully connected layer
        layers.Dense(128, activation="relu"),

        # Output layer: 62 classes
        layers.Dense(62, activation="softmax")
    ])

    return model


# Build the model
model = build_emnist_model()

# Display architecture
model.summary()
