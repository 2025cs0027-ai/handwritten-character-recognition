
import tensorflow as tf
from tensorflow.keras import layers, models

def build_model():

    model = models.Sequential([

        # Input image
        layers.Input(shape=(28, 28, 1)),

        # First convolution layer
        layers.Conv2D(32, (3, 3), activation="relu"),

        # First pooling layer
        layers.MaxPooling2D((2, 2)),

        # Second convolution layer
        layers.Conv2D(64, (3, 3), activation="relu"),

        # Second pooling layer
        layers.MaxPooling2D((2, 2)),

        # Flatten the feature maps
        layers.Flatten(),

        # Fully connected layer
        layers.Dense(64, activation="relu"),

        # Output layer
        layers.Dense(10, activation="softmax")
    ])

    return model


# Build the CNN
model = build_model()

# Display the model architecture
model.summary()
