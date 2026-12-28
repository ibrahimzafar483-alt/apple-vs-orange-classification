"""
Quick demo - uses the two trained models, so no training is needed
------------------------------------------------------------------
Usage:
  python run_demo.py                 test 8 random images from the test set
  python run_demo.py my_fruit.jpg    test your own apple or orange photo
"""

import os
import random
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # hide TensorFlow info messages

import keras
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
CLASSES = ["apple", "orange"]
IMAGE_SIZE = (128, 128)
MODEL_FILES = {"Custom CNN": "custom_cnn.keras", "ResNet50": "resnet50.keras"}


@keras.saving.register_keras_serializable(package="fruit")
class ResNetPreprocess(keras.layers.Layer):
    """Same preprocessing layer as in the notebook (needed to load ResNet50)."""

    def call(self, images):
        return keras.applications.resnet50.preprocess_input(images)


def load_image(path):
    """Prepare an image exactly like the training data (colour, 128 x 128)."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB").resize(IMAGE_SIZE), dtype=np.float32)


def choose_files():
    """Use the image given by the user, or 4 random test images of each class."""
    if len(sys.argv) > 1:
        return [(Path(sys.argv[1]), None)]
    chosen = []
    for name in CLASSES:
        files = sorted((HERE / "data" / "test" / name).glob("*.jpeg"))
        chosen += [(file, name) for file in random.sample(files, 4)]
    return chosen


def describe(probability):
    """Turn the probability of 'orange' into a class name and a confidence."""
    is_orange = probability >= 0.5
    return CLASSES[int(is_orange)], probability if is_orange else 1 - probability


def main():
    missing = [f for f in MODEL_FILES.values() if not (HERE / "models" / f).exists()]
    if missing:
        sys.exit(f"Trained model not found: {missing}. Run the notebook first.")

    files = choose_files()
    batch = np.stack([load_image(path) for path, _ in files])

    print("Loading the two trained models...")
    scores = {}
    for title, file in MODEL_FILES.items():
        model = keras.models.load_model(HERE / "models" / file, compile=False)
        scores[title] = model.predict(batch, verbose=0).ravel()

    # Print the prediction of each model for every image
    for i, (path, actual) in enumerate(files):
        print(f"\n{path.name}  (actual: {actual or 'unknown'})")
        for title, values in scores.items():
            name, confidence = describe(values[i])
            print(f"   {title:<11} -> {name:<7} confidence {confidence:.1%}")

    # Show the images with both predictions
    columns = min(4, len(files))
    rows = -(-len(files) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(3.4 * columns, 3.9 * rows), squeeze=False)
    for i, (ax, (path, actual)) in enumerate(zip(axes.ravel(), files)):
        lines = [f"Actual: {actual or 'unknown'}"]
        names = []
        for title, values in scores.items():
            name, confidence = describe(values[i])
            names.append(name)
            lines.append(f"{title}: {name} ({confidence:.0%})")
        correct = actual is None or all(name == actual for name in names)
        ax.imshow(batch[i].astype("uint8"))
        ax.set_title("\n".join(lines), color="black" if correct else "red", fontsize=10)
        ax.axis("off")
    figure.tight_layout()
    figure.savefig(HERE / "outputs" / "demo_result.png", dpi=150)
    print("\nPicture saved: outputs/demo_result.png (close the window to finish)")
    plt.show()


if __name__ == "__main__":
    main()
