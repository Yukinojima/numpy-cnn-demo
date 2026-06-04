"""
Inference script for the NumPy CNN.

Loads weights from cnn_numpy.py and prints per-sample predictions
with softmax confidence scores.
"""

import argparse

import numpy as np

from cnn_numpy import (
    CLASS_NAMES,
    NUM_CLASSES,
    SimpleCNN,
    accuracy,
    make_dataset,
    make_pattern,
    train_test_split,
)


def demo_samples_per_class(count=2, seed=99):
    """Fresh synthetic images (not used during training) for a quick demo."""
    rng = np.random.default_rng(seed)
    images = []
    labels = []
    for class_id in range(NUM_CLASSES):
        for _ in range(count):
            images.append(make_pattern(class_id, rng))
            labels.append(class_id)
    x = np.asarray(images, dtype=np.float32)[:, None, :, :]
    y = np.asarray(labels, dtype=np.int64)
    return x, y


def print_predictions(model, x, y):
    """Print true label, predicted label, and probability of the prediction."""
    pred = model.predict(x)
    probs = model.predict_proba(x)

    for i in range(len(y)):
        true_name = CLASS_NAMES[y[i]]
        pred_name = CLASS_NAMES[pred[i]]
        conf = float(probs[i, pred[i]])
        ok = "OK" if pred[i] == y[i] else "MISS"
        print(
            f"[{i:02d}] true={true_name:10s} pred={pred_name:10s} "
            f"conf={conf:.3f} {ok}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Run inference with saved NumPy CNN weights."
    )
    parser.add_argument(
        "--weights",
        default="cnn_numpy_weights.npz",
        help="Path to weights saved by cnn_numpy.py",
    )
    parser.add_argument(
        "--mode",
        choices=["demo", "test"],
        default="demo",
        help="demo: one batch per class; test: held-out split from dataset",
    )
    parser.add_argument("--samples-per-class", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    model = SimpleCNN.load(args.weights)
    print(f"Loaded weights: {args.weights}")
    print(f"Classes: {', '.join(CLASS_NAMES)}")

    if args.mode == "demo":
        x, y = demo_samples_per_class(count=args.samples_per_class, seed=args.seed)
        print(f"\nDemo inference on {len(y)} synthetic images:")
    else:
        # Same seed/split as training so metrics are comparable.
        x, y = make_dataset(samples_per_class=200, seed=args.seed)
        _, _, x, y = train_test_split(x, y, test_ratio=0.2)
        print(f"\nTest-set inference on {len(y)} images:")

    print_predictions(model, x, y)
    acc = accuracy(model, x, y)
    print(f"\nAccuracy: {acc:.3f} ({int(acc * len(y))}/{len(y)})")


if __name__ == "__main__":
    main()
