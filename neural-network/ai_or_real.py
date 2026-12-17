"""Train a small neural network to classify AI-generated and real face images.

The source dataset stores images in separate ``ai_generated`` and ``real``
folders, each subdivided into ``part_1`` and ``part_2``. Labels are rebuilt
from the source folders because the dataset's default labels identify the
parts rather than whether an image is AI-generated or real.

To start this program create venv with python 3.11 using this command:
py -3.11 -m venv .venv
Then install dependencies using this command:
pip install -r requirements.txt
After the dependencies are installed you should be able to run the program

Nikifor Koseda, Mateusz Aftanas
"""

import numpy as np
import tensorflow as tf
from datasets import ClassLabel, Image, load_dataset


DATASET_NAME = "shravya11/human-faces-dataset"
CLASS_NAMES = ("AI-generated", "Real")
IMAGE_SIZE = (64, 64)


def label_from_image_path(image_path):
    """Return the binary class label encoded by an image's source folder.

    Parameters:
        image_path (str): Cached path to an image from the dataset.

    Returns:
        int: Zero for AI-generated images or one for real images.

    Raises:
        ValueError: If the path does not identify either source folder.
    """
    path_parts = set(image_path.replace("\\", "/").lower().split("/"))

    if "ai_generated" in path_parts:
        return 0
    if "real" in path_parts:
        return 1
    raise ValueError(f"Cannot determine image class from dataset path: {image_path}")


def prepare_split(split):
    """Resize a dataset split and return NumPy image and label arrays.

    Parameters:
        split (datasets.Dataset): Images and binary labels for one data split.

    Returns:
        tuple: Image array shaped (samples, height, width, 3) and label array.
    """
    images = []
    labels = []

    for example in split:
        image = example["image"].convert("RGB").resize(IMAGE_SIZE)
        images.append(np.asarray(image, dtype=np.uint8))
        labels.append(example["label"])

    return np.stack(images), np.asarray(labels, dtype=np.int32)


def main():
    """Load the face dataset, train the classifier, and report test results."""
    dataset = load_dataset(DATASET_NAME, split="train")
    dataset = dataset.cast_column("image", Image(decode=False))
    dataset = dataset.remove_columns("label")
    dataset = dataset.map(
        lambda example: {
            "label": label_from_image_path(example["image"]["path"])
        }
    )
    dataset = dataset.cast_column("label", ClassLabel(names=list(CLASS_NAMES)))
    dataset = dataset.cast_column("image", Image())
    splits = dataset.train_test_split(
        test_size=0.2,
        seed=42,
        stratify_by_column="label",
    )

    train_images, train_labels = prepare_split(splits["train"])
    test_images, test_labels = prepare_split(splits["test"])
    print(f"Training images: {len(train_images)}")
    print(f"Test images: {len(test_images)}")

    tf.keras.utils.set_random_seed(42)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(*IMAGE_SIZE, 3), dtype=tf.uint8),
            tf.keras.layers.Rescaling(1.0 / 255),
            tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        train_images,
        train_labels,
        epochs=10,
        batch_size=32,
        verbose=1,
    )

    results = model.evaluate(
        test_images,
        test_labels,
        verbose=1,
        return_dict=True,
    )
    print(f"Test accuracy: {results['accuracy']:.2%}")

    predictions = model.predict(test_images[:5], verbose=0).reshape(-1) >= 0.5
    for prediction, label in zip(predictions, test_labels[:5]):
        print(
            f"Predicted: {CLASS_NAMES[int(prediction)]}, "
            f"actual: {CLASS_NAMES[label]}"
        )


if __name__ == "__main__":
    main()
