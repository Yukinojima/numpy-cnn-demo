"""
Tiny CNN for 8x8 pattern classification, implemented with NumPy only.

Pipeline: Conv(1->4) -> ReLU -> MaxPool(2x2) -> FC(36->4) -> Softmax.
Designed as a readable golden model before FPGA porting.
"""

import argparse
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np


# --- Dataset constants -------------------------------------------------------

IMAGE_SIZE = 8
NUM_CLASSES = 4
CLASS_NAMES = ["vertical", "horizontal", "diag", "anti_diag"]


# --- Synthetic dataset -------------------------------------------------------


def make_pattern(class_id, rng):
    """Create one noisy 8x8 training image for a simple local CNN demo."""
    image = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    # Small random shift makes the task harder than fixed-center patterns.
    shift = int(rng.integers(-1, 2))

    if class_id == 0:
        # Vertical bar: two adjacent columns near the image center.
        col = np.clip(IMAGE_SIZE // 2 + shift, 1, IMAGE_SIZE - 2)
        image[:, col - 1 : col + 1] = 1.0
    elif class_id == 1:
        # Horizontal bar: two adjacent rows near the center.
        row = np.clip(IMAGE_SIZE // 2 + shift, 1, IMAGE_SIZE - 2)
        image[row - 1 : row + 1, :] = 1.0
    elif class_id == 2:
        # Main diagonal (\): primary pixel plus a dim neighbor for thickness.
        for i in range(IMAGE_SIZE):
            j = np.clip(i + shift, 0, IMAGE_SIZE - 1)
            image[i, j] = 1.0
            if j + 1 < IMAGE_SIZE:
                image[i, j + 1] = 0.7
    elif class_id == 3:
        # Anti-diagonal (/).
        for i in range(IMAGE_SIZE):
            j = np.clip(IMAGE_SIZE - 1 - i + shift, 0, IMAGE_SIZE - 1)
            image[i, j] = 1.0
            if j - 1 >= 0:
                image[i, j - 1] = 0.7
    else:
        raise ValueError(f"Unsupported class_id: {class_id}")

    noise = rng.normal(loc=0.0, scale=0.12, size=image.shape).astype(np.float32)
    image = np.clip(image + noise, 0.0, 1.0)
    return image


def make_dataset(samples_per_class=200, seed=7):
    """Build (N, 1, 8, 8) images and integer labels, shuffled."""
    rng = np.random.default_rng(seed)
    images = []
    labels = []

    for class_id in range(NUM_CLASSES):
        for _ in range(samples_per_class):
            images.append(make_pattern(class_id, rng))
            labels.append(class_id)

    # Add channel dimension: (N, H, W) -> (N, 1, H, W).
    x = np.asarray(images, dtype=np.float32)[:, None, :, :]
    y = np.asarray(labels, dtype=np.int64)

    order = rng.permutation(len(y))
    return x[order], y[order]


def train_test_split(x, y, test_ratio=0.2):
    """Front slice = train, tail = test (data already shuffled)."""
    split_at = int(len(y) * (1.0 - test_ratio))
    return x[:split_at], y[:split_at], x[split_at:], y[split_at:]


def one_hot(y, num_classes):
    """Utility for one-hot labels (not used in current training loop)."""
    out = np.zeros((len(y), num_classes), dtype=np.float32)
    out[np.arange(len(y)), y] = 1.0
    return out


# --- Convolution (valid, no padding) ----------------------------------------


def conv2d_forward(x, weight, bias):
    """
    Valid 2D convolution.

    x: (batch, in_c, H, W)
    weight: (out_c, in_c, kH, kW)
    Returns: (batch, out_c, H-kH+1, W-kW+1)
    """
    batch, in_channels, height, width = x.shape
    out_channels, _, kernel_h, kernel_w = weight.shape
    out_h = height - kernel_h + 1
    out_w = width - kernel_w + 1
    out = np.zeros((batch, out_channels, out_h, out_w), dtype=np.float32)

    # Explicit loops mirror a straightforward FPGA sliding-window design.
    for n in range(batch):
        for f in range(out_channels):
            for i in range(out_h):
                for j in range(out_w):
                    region = x[n, :, i : i + kernel_h, j : j + kernel_w]
                    out[n, f, i, j] = np.sum(region * weight[f]) + bias[f]

    return out


def conv2d_backward(dout, x, weight):
    """Backprop through conv2d_forward; accumulates over the batch."""
    batch, _, height, width = x.shape
    out_channels, in_channels, kernel_h, kernel_w = weight.shape
    _, _, out_h, out_w = dout.shape

    dx = np.zeros_like(x, dtype=np.float32)
    dweight = np.zeros_like(weight, dtype=np.float32)
    dbias = np.zeros((out_channels,), dtype=np.float32)

    for n in range(batch):
        for f in range(out_channels):
            for i in range(out_h):
                for j in range(out_w):
                    grad = dout[n, f, i, j]
                    region = x[n, :, i : i + kernel_h, j : j + kernel_w]
                    dweight[f] += grad * region
                    dx[n, :, i : i + kernel_h, j : j + kernel_w] += grad * weight[f]
                    dbias[f] += grad

    return dx, dweight, dbias


# --- ReLU ---------------------------------------------------------------------


def relu_forward(x):
    return np.maximum(x, 0.0)


def relu_backward(dout, x):
    """Mask gradient where the pre-activation was non-positive."""
    return dout * (x > 0.0)


# --- Max pooling --------------------------------------------------------------


def maxpool2d_forward(x, pool_size=2, stride=2):
    """2x2 max pool; 6x6 feature maps become 3x3."""
    batch, channels, height, width = x.shape
    out_h = (height - pool_size) // stride + 1
    out_w = (width - pool_size) // stride + 1
    out = np.zeros((batch, channels, out_h, out_w), dtype=np.float32)

    for n in range(batch):
        for c in range(channels):
            for i in range(out_h):
                for j in range(out_w):
                    h0 = i * stride
                    w0 = j * stride
                    region = x[n, c, h0 : h0 + pool_size, w0 : w0 + pool_size]
                    out[n, c, i, j] = np.max(region)

    return out


def maxpool2d_backward(dout, x, pool_size=2, stride=2):
    """
    Route upstream gradient to max positions in each pool window.

    Ties (multiple pixels equal to max) split the gradient evenly.
    """
    batch, channels, height, width = x.shape
    _, _, out_h, out_w = dout.shape
    dx = np.zeros_like(x, dtype=np.float32)

    for n in range(batch):
        for c in range(channels):
            for i in range(out_h):
                for j in range(out_w):
                    h0 = i * stride
                    w0 = j * stride
                    region = x[n, c, h0 : h0 + pool_size, w0 : w0 + pool_size]
                    mask = region == np.max(region)
                    dx[n, c, h0 : h0 + pool_size, w0 : w0 + pool_size] += (
                        dout[n, c, i, j] * mask / np.sum(mask)
                    )

    return dx


# --- Loss ---------------------------------------------------------------------


def softmax_cross_entropy(logits, y):
    """
    Mean cross-entropy with numerically stable softmax.

    y: integer class indices, shape (batch,).
    """
    # Subtract per-row max before exp to avoid overflow.
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
    loss = -np.mean(np.log(probs[np.arange(len(y)), y] + 1e-8))
    return loss, probs


def clip_gradients(*grads, max_norm=1.0):
    """Scale all gradient arrays together if their global L2 norm exceeds max_norm."""
    if max_norm is None or max_norm <= 0:
        return grads
    total_sq = 0.0
    for grad in grads:
        total_sq += float(np.sum(grad * grad))
    total_norm = np.sqrt(total_sq)
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-8)
        return tuple(grad * scale for grad in grads)
    return grads


# --- Model --------------------------------------------------------------------


@dataclass
class Cache:
    """Intermediate activations kept for backpropagation."""

    x: np.ndarray
    conv: np.ndarray
    relu: np.ndarray
    pool: np.ndarray
    flat: np.ndarray


class SimpleCNN:
    """
    Minimal CNN: Conv -> ReLU -> MaxPool -> FC.

    Tensor flow for batch N:
      (N,1,8,8) -> (N,4,6,6) -> (N,4,3,3) -> (N,36) -> (N,4) logits
    """

    def __init__(self, seed=1):
        rng = np.random.default_rng(seed)
        # Xavier-style scale: sqrt(2 / fan_in) for stable early training.
        conv_fan_in = 1 * 3 * 3
        fc_fan_in = 4 * 3 * 3
        conv_std = np.sqrt(2.0 / conv_fan_in)
        fc_std = np.sqrt(2.0 / fc_fan_in)
        self.conv_w = (conv_std * rng.normal(size=(4, 1, 3, 3))).astype(np.float32)
        self.conv_b = np.zeros((4,), dtype=np.float32)
        self.fc_w = (fc_std * rng.normal(size=(fc_fan_in, NUM_CLASSES))).astype(np.float32)
        self.fc_b = np.zeros((NUM_CLASSES,), dtype=np.float32)

    def forward(self, x):
        conv = conv2d_forward(x, self.conv_w, self.conv_b)
        relu = relu_forward(conv)
        pool = maxpool2d_forward(relu)
        flat = pool.reshape(len(x), -1)
        logits = flat @ self.fc_w + self.fc_b
        return logits, Cache(x=x, conv=conv, relu=relu, pool=pool, flat=flat)

    def train_step(self, x, y, lr, grad_clip=1.0):
        """One SGD step: forward, softmax loss, backward, clip, update."""
        logits, cache = self.forward(x)
        if not np.all(np.isfinite(logits)):
            raise FloatingPointError("Non-finite logits during training.")

        loss, probs = softmax_cross_entropy(logits, y)

        # Gradient of mean softmax-cross-entropy w.r.t. logits.
        dlogits = probs.copy()
        dlogits[np.arange(len(y)), y] -= 1.0
        dlogits /= len(y)

        # Backprop: FC -> reshape -> pool -> relu -> conv.
        dfc_w = cache.flat.T @ dlogits
        dfc_b = np.sum(dlogits, axis=0)
        dflat = dlogits @ self.fc_w.T
        dpool = dflat.reshape(cache.pool.shape)
        drelu = maxpool2d_backward(dpool, cache.relu)
        dconv = relu_backward(drelu, cache.conv)
        _, dconv_w, dconv_b = conv2d_backward(dconv, cache.x, self.conv_w)

        dfc_w, dfc_b, dconv_w, dconv_b = clip_gradients(
            dfc_w, dfc_b, dconv_w, dconv_b, max_norm=grad_clip
        )

        self.fc_w -= lr * dfc_w
        self.fc_b -= lr * dfc_b
        self.conv_w -= lr * dconv_w
        self.conv_b -= lr * dconv_b

        return loss

    def predict(self, x):
        logits, _ = self.forward(x)
        return np.argmax(logits, axis=1)

    def predict_proba(self, x):
        """Class probabilities from softmax(logits)."""
        logits, _ = self.forward(x)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    @classmethod
    def load(cls, path):
        """Restore weights from an npz file written by save()."""
        with np.load(path, allow_pickle=True) as data:
            model = cls.__new__(cls)
            model.conv_w = np.asarray(data["conv_w"], dtype=np.float32)
            model.conv_b = np.asarray(data["conv_b"], dtype=np.float32)
            model.fc_w = np.asarray(data["fc_w"], dtype=np.float32)
            model.fc_b = np.asarray(data["fc_b"], dtype=np.float32)
        return model

    def save(self, path):
        np.savez(
            path,
            conv_w=self.conv_w,
            conv_b=self.conv_b,
            fc_w=self.fc_w,
            fc_b=self.fc_b,
            class_names=np.asarray(CLASS_NAMES),
        )


# --- Training utilities -------------------------------------------------------


def accuracy(model, x, y):
    pred = model.predict(x)
    return float(np.mean(pred == y))


def iterate_minibatches(x, y, batch_size, rng):
    """Yield shuffled mini-batches each epoch."""
    order = rng.permutation(len(y))
    for start in range(0, len(y), batch_size):
        idx = order[start : start + batch_size]
        yield x[idx], y[idx]


def plot_predictions(model, x, y, path, count=8):
    """Save a row of grayscale images with true (T) and predicted (P) labels."""
    count = min(count, len(y))
    pred = model.predict(x[:count])

    fig, axes = plt.subplots(1, count, figsize=(1.7 * count, 2.2))
    if count == 1:
        axes = [axes]

    for ax, image, label, guess in zip(axes, x[:count, 0], y[:count], pred):
        ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(f"T:{CLASS_NAMES[label]}\nP:{CLASS_NAMES[guess]}", fontsize=8)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train a tiny NumPy CNN locally.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Global L2 norm cap for gradients (0 disables clipping).",
    )
    parser.add_argument("--samples-per-class", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    x, y = make_dataset(samples_per_class=args.samples_per_class, seed=args.seed)
    x_train, y_train, x_test, y_test = train_test_split(x, y)

    model = SimpleCNN(seed=args.seed)
    rng = np.random.default_rng(args.seed + 100)

    print("Dataset:", x_train.shape, "train,", x_test.shape, "test")
    print("Model: Conv(1->4, 3x3) -> ReLU -> MaxPool(2x2) -> FC(36->4)")

    for epoch in range(1, args.epochs + 1):
        losses = []
        for xb, yb in iterate_minibatches(x_train, y_train, args.batch_size, rng):
            losses.append(
                model.train_step(xb, yb, args.lr, grad_clip=args.grad_clip)
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            train_acc = accuracy(model, x_train, y_train)
            test_acc = accuracy(model, x_test, y_test)
            print(
                f"Epoch {epoch:02d} | "
                f"loss={np.mean(losses):.4f} | "
                f"train_acc={train_acc:.3f} | "
                f"test_acc={test_acc:.3f}"
            )

    weights_path = "cnn_numpy_weights.npz"
    preview_path = "cnn_numpy_predictions.png"
    model.save(weights_path)
    plot_predictions(model, x_test, y_test, preview_path)

    print(f"Saved weights: {weights_path}")
    print(f"Saved prediction preview: {preview_path}")


if __name__ == "__main__":
    main()
