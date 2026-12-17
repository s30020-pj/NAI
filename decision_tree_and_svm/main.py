"""
Classification of wheat seeds and handwritten digits using Decision Tree and Support Vector Machine (SVM).

Author: Mateusz Aftanas i Nikifor Koseda

Usage: pip install -r requirements.txt
       python main.py

Wheat Seeds: https://archive.ics.uci.edu/dataset/236/seeds
Optical Recognition of Handwritten Digits (1797 samples in sklearn):
https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits
https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay


# Compare the same parameters on the same validation folds.
def choose_model(models, X_train, y_train, cv):
    """Select and fit the model with the highest mean validation accuracy.

    Parameters:
        models (dict): Named classifier candidates.
        X_train (array-like): Training feature data.
        y_train (array-like): Training class labels.
        cv (object): Cross-validation splitter.

    Returns:
        tuple: The selected model name and fitted classifier.
    """
    best_score = -1
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        print(f"{name:40} {scores.mean():.4f} (+/- {scores.std():.4f})")
        if scores.mean() > best_score:
            best_score = scores.mean()
            best_name = name
            best_model = model

    print("Selected:", best_name)
    best_model.fit(X_train, y_train)
    return best_name, best_model


def classify(name, X, y, axes):
    """Train, compare and evaluate classifiers for one dataset."""
    print("\n" + "=" * 60)
    print(name)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print(f"Samples: {len(X)} | Train: {len(X_train)} | Test: {len(X_test)}")

    # Decision tree: compare Gini and entropy at different depths.
    trees = {}
    for criterion in ["gini", "entropy"]:
        for depth in [3, 8, None]:
            trees[f"{criterion}, depth={depth}"] = DecisionTreeClassifier(
                criterion=criterion, max_depth=depth, random_state=42
            )

    # SVM: compare kernels, then change one parameter at a time.
    svms = {
        "linear, C=1": SVC(kernel="linear", C=1),
        "rbf, C=1, gamma=scale": SVC(kernel="rbf", C=1, gamma="scale"),
        "poly, C=1, gamma=scale, degree=3": SVC(kernel="poly", C=1, gamma="scale", degree=3),
        "sigmoid, C=1, gamma=scale": SVC(kernel="sigmoid", C=1, gamma="scale"),
        "rbf, C=0.1, gamma=scale": SVC(kernel="rbf", C=0.1, gamma="scale"),
        "rbf, C=10, gamma=scale": SVC(kernel="rbf", C=10, gamma="scale"),
        "rbf, C=1, gamma=0.01": SVC(kernel="rbf", C=1, gamma=0.01),
        "rbf, C=1, gamma=1": SVC(kernel="rbf", C=1, gamma=1),
        "poly, C=1, gamma=scale, degree=2": SVC(kernel="poly", C=1, gamma="scale", degree=2),
    }
    # Pipeline fits the scaler only on the training part of each fold.
    svms = {name: make_pipeline(StandardScaler(), model) for name, model in svms.items()}

    print("\nDecision Tree - 5-fold CV accuracy:")
    tree_name, tree = choose_model(trees, X_train, y_train, cv)
    print("\nSVM - 5-fold CV accuracy:")
    svm_name, svm = choose_model(svms, X_train, y_train, cv)

    print("\nHeld-out test results:")
    for title, model, ax in [("Decision Tree", tree, axes[1]), ("SVM", svm, axes[2])]:
        prediction = model.predict(X_test)
        print(f"\n{title} | Accuracy: {accuracy_score(y_test, prediction):.4f}")
        print(classification_report(y_test, prediction, digits=4, zero_division=0))
        ConfusionMatrixDisplay.from_predictions(y_test, prediction, ax=ax, colorbar=False)
        ax.set_title(f"{name} - {title}")

    # Example classification: three unseen samples, using all input features.
    samples = X_test[:3]
    tree_pred = tree.predict(samples)
    svm_pred = svm.predict(samples)
    print("Example input (first sample):\n", samples[0])
    print("Actual classes: ", y_test[:3])
    print("Decision Tree:  ", tree_pred)
    print("SVM:            ", svm_pred)

    # Show raw data, not a reduced feature set used for training.
    if name == "Seeds":
        for label, class_name in [(1, "Kama"), (2, "Rosa"), (3, "Canadian")]:
            axes[0].scatter(X[y == label, 0], X[y == label, 6], label=class_name)
        axes[0].set(xlabel="Area", ylabel="Groove length", title="Seeds - input data")
        axes[0].legend()
    else:
        axes[0].imshow(samples[0].reshape(8, 8), cmap="gray_r")
        axes[0].set_title(f"Digits: actual={y_test[0]}, tree={tree_pred[0]}, SVM={svm_pred[0]}")
        axes[0].axis("off")

    return (tree_name, tree.score(X_test, y_test)), (svm_name, svm.score(X_test, y_test))


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    seeds = np.loadtxt(folder / "seeds_dataset.txt")
    digits = load_digits()

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    seeds_results = classify("Seeds", seeds[:, :-1], seeds[:, -1].astype(int), axes[0])
    digits_results = classify("Digits", digits.data, digits.target, axes[1])

    print("\nFinal test accuracy (models selected using CV only):")
    for name, results in [("Seeds", seeds_results), ("Digits", digits_results)]:
        for algorithm, (params, score) in zip(["Tree", "SVM"], results):
            print(f"{name:6} | {algorithm:4} | {params:40} | {score:.2%}")

    fig.tight_layout()
    fig.savefig(folder / "visualization.png", dpi=130)
    plt.show()
