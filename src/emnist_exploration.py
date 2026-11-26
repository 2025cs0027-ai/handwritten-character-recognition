
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
import numpy as np

# 1. Load the EMNIST ByClass dataset
(ds_train, ds_test), info = tfds.load(
    "emnist/byclass",
    split=["train", "test"],
    as_supervised=True,
    with_info=True
)

# Convert EMNIST class ID into its character
def get_character(label):

    if label < 10:
        return str(label)

    elif label < 36:
        return chr(label - 10 + ord('A'))

    else:
        return chr(label - 36 + ord('a'))
    


# 2. Display dataset information
print("Dataset information:")
print(info)

# 3. Get the total number of training and testing images
print("\nTraining examples:", info.splits["train"].num_examples)
print("Testing examples:", info.splits["test"].num_examples)

# Display sample images with corrected orientation

plt.figure(figsize=(12, 6))

for i, (image, label) in enumerate(ds_train.take(10)):

    image = image.numpy()

    # Correct image orientation
    image = np.transpose(image, (1, 0, 2))

    image = image.squeeze()

    # Convert label into character
    character = get_character(int(label.numpy()))

    plt.subplot(2, 5, i + 1)
    plt.imshow(image, cmap="gray")
    plt.title(f"Character: {character}")
    plt.axis("off")

plt.tight_layout()
plt.show()