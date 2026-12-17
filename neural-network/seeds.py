"""Train and evaluate a neural network that classifies wheat seed varieties.

The script reads the local seeds dataset, splits it into training and test sets,
and reports the test accuracy and predictions for several held-out samples.

To start this program create venv with python 3.11 using this command:
py -3.11 -m venv .venv
Then install dependencies using this command:
pip install -r requirements.txt
After the dependencies are installed you should be able to run the program

Nikifor Koseda, Mateusz Aftanas
"""

from pathlib import Path

import numpy as np
import tensorflow as tf


def print_confusion_matrix(actual_labels, predicted_labels, class_names):
    """Create and print a labeled confusion matrix for classification results.

    Rows represent actual classes, and columns represent predicted classes.
    """
    matrix = tf.math.confusion_matrix(
        actual_labels,
        predicted_labels,
        num_classes=len(class_names),
    ).numpy()
    label_width = max(
        len("Actual / Predicted"),
        max(len(name) for name in class_names),
    )
    cell_width = max(
        8,
        max(len(name) for name in class_names),
        max(len(str(int(value))) for value in matrix.flat),
    )

    header = (
        f"{'Actual / Predicted':<{label_width}} | "
        + " | ".join(f"{name:>{cell_width}}" for name in class_names)
    )
    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print(header)
    print("-" * len(header))

    for name, row in zip(class_names, matrix):
        counts = " | ".join(f"{int(value):>{cell_width}}" for value in row)
        print(f"{name:<{label_width}} | {counts}")


def main():
    """Train the classifier and print its accuracy and confusion matrix."""
    data = np.loadtxt(Path(__file__).with_name("seeds_dataset.txt"))
    features = data[:, :7].astype(np.float32)
    labels = data[:, 7].astype(np.int32) - 1

    tf.keras.utils.set_random_seed(42)
    indices = np.random.default_rng(42).permutation(len(features))
    split = int(len(indices) * 0.8)
    train_indices, test_indices = indices[:split], indices[split:]

    normalizer = tf.keras.layers.Normalization()
    normalizer.adapt(features[train_indices])

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(features.shape[1],)),
            normalizer,
            tf.keras.layers.Dense(14, activation="relu"),
            tf.keras.layers.Dense(6, activation="relu"),
            tf.keras.layers.Dense(3, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        features[train_indices],
        labels[train_indices],
        epochs=100,
        batch_size=16,
        verbose=1,
    )

    results = model.evaluate(
        features[test_indices],
        labels[test_indices],
        verbose=1,
        return_dict=True,
    )
    accuracy = results["accuracy"]
    print(f"Test accuracy: {accuracy:.2%}")

    varieties = ("Kama", "Rosa", "Canadian")
    actual_labels = labels[test_indices]
    predictions = model.predict(features[test_indices], verbose=0).argmax(axis=1)
    print_confusion_matrix(
        actual_labels,
        predictions,
        varieties,
    )

    for prediction in predictions[:5]:
        print(f"Predicted seed variety: {varieties[prediction]}")


if __name__ == "__main__":
    main()