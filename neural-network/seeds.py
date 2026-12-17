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


def main():
    """Load seed data, train the neural network, and print evaluation results."""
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
    predictions = model.predict(features[test_indices[:5]], verbose=0).argmax(axis=1)
    for prediction in predictions:
        print(f"Predicted seed variety: {varieties[prediction]}")


if __name__ == "__main__":
    main()