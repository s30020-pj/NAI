"""Train and evaluate a convolutional neural network on the CIFAR-10 dataset.

The CIFAR-10 archive is loaded from the file next to this script, then a small
TensorFlow model is trained and used to classify five test images.

To start this program create venv with python 3.11 using this command:
py -3.11 -m venv .venv
Then install dependencies using this command:
pip install -r requirements.txt
After the dependencies are installed you should be able to run the program

Nikifor Koseda, Mateusz Aftanas
"""

import pickle
import tarfile
from pathlib import Path

import numpy as np
import tensorflow as tf


CLASS_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def load_batch(archive, batch_name):
    """Load one CIFAR-10 batch from an open TAR archive.

    Parameters:
        archive (tarfile.TarFile): Open CIFAR-10 archive.
        batch_name (str): Name of the batch stored inside the archive.

    Returns:
        tuple: NumPy arrays containing images and integer labels.
    """
    member = archive.extractfile(f"cifar-10-batches-py/{batch_name}")
    if member is None:
        raise FileNotFoundError(f"{batch_name} is missing from the CIFAR-10 archive")

    with member:
        batch = pickle.load(member, encoding="bytes")

    images = np.asarray(batch[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
    images = images.transpose(0, 2, 3, 1)
    labels = np.asarray(batch[b"labels"], dtype=np.int32)
    return images, labels


def main():
    """Load CIFAR-10 data, train the model, and print evaluation results."""
    archive_path = Path(__file__).with_name("cifar-10-python.tar.gz")
    with tarfile.open(archive_path, "r:gz") as archive:
        training_batches = [load_batch(archive, f"data_batch_{i}") for i in range(1, 6)]
        test_images, test_labels = load_batch(archive, "test_batch")

    train_images = np.concatenate([images for images, _ in training_batches])
    train_labels = np.concatenate([labels for _, labels in training_batches])

    tf.keras.utils.set_random_seed(42)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(32, 32, 3), dtype=tf.uint8),
            tf.keras.layers.Rescaling(1.0 / 255),
            tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(train_images, train_labels, epochs=10, batch_size=64, verbose=1)

    results = model.evaluate(test_images, test_labels, verbose=1, return_dict=True)
    print(f"Test accuracy: {results['accuracy']:.2%}")

    predictions = model.predict(test_images[:5], verbose=0).argmax(axis=1)
    for prediction, label in zip(predictions, test_labels[:5]):
        print(f"Predicted: {CLASS_NAMES[prediction]}, actual: {CLASS_NAMES[label]}")


if __name__ == "__main__":
    main()