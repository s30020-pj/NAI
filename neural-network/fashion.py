"""Train and evaluate a neural network on the Fashion MNIST dataset.

The script normalizes the images, trains a small TensorFlow classifier, and
prints test accuracy plus predictions for five held-out images.

To start this program create venv with python 3.11 using this command:
py -3.11 -m venv .venv
Then install dependencies using this command:
pip install -r requirements.txt
After the dependencies are installed you should be able to run the program

Nikifor Koseda, Mateusz Aftanas
"""

import tensorflow as tf


CLASS_NAMES = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)


def main():
    """Load Fashion MNIST, train the model, and print evaluation results."""
    (train_images, train_labels), (test_images, test_labels) = (
        tf.keras.datasets.fashion_mnist.load_data()
    )
    train_images = train_images.astype("float32") / 255.0
    test_images = test_images.astype("float32") / 255.0

    tf.keras.utils.set_random_seed(42)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28)),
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

    model.fit(train_images, train_labels, epochs=10, batch_size=32, verbose=1)

    results = model.evaluate(test_images, test_labels, verbose=1, return_dict=True)
    print(f"Test accuracy: {results['accuracy']:.2%}")

    predictions = model.predict(test_images[:5], verbose=0).argmax(axis=1)
    for prediction, label in zip(predictions, test_labels[:5]):
        print(
            f"Predicted: {CLASS_NAMES[prediction]}, "
            f"actual: {CLASS_NAMES[label]}"
        )


if __name__ == "__main__":
    main()