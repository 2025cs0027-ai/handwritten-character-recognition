
import tensorflow as tf
import tensorflow_datasets as tfds

# 1. Load EMNIST ByClass
(ds_train, ds_test), info = tfds.load(
    "emnist/byclass",
    split=["train", "test"],
    as_supervised=True,
    with_info=True
)

# 2. Preprocessing function
def preprocess_image(image, label):

    # Correct image orientation
    image = tf.transpose(image, perm=[1, 0, 2])

    # Normalize pixel values from 0-255 to 0-1
    image = tf.cast(image, tf.float32) / 255.0

    # Keep the label as an integer
    label = tf.cast(label, tf.int64)

    return image, label


# 3. Apply preprocessing
ds_train = ds_train.map(preprocess_image)
ds_test = ds_test.map(preprocess_image)

# 4. Create batches
BATCH_SIZE = 64

ds_train = ds_train.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
ds_test = ds_test.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

print("Preprocessing completed!")
print("Number of classes:", info.features["label"].num_classes)

# 5. Inspect one batch
for images, labels in ds_train.take(1):

    print("\nBatch information")
    print("-----------------")

    print("Images shape:", images.shape)
    print("Labels shape:", labels.shape)

    print("Pixel minimum:", tf.reduce_min(images).numpy())
    print("Pixel maximum:", tf.reduce_max(images).numpy())

    print("First 10 labels:", labels[:10].numpy())

    # Display the first image
    import matplotlib.pyplot as plt

    plt.imshow(images[0].numpy().squeeze(), cmap="gray")
    plt.title(f"Label: {labels[0].numpy()}")
    plt.axis("off")
    plt.show()