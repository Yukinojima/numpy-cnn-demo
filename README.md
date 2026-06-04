# Local CNN First Version

This folder contains a first local CNN prototype written in Python.

The code uses only NumPy and Matplotlib, so it can run on this machine without
PyTorch, torchvision, sklearn, or internet downloads.

## Model

```text
Input: 1 x 8 x 8 grayscale image
Conv:  1 -> 4 channels, 3 x 3 kernel, valid convolution
ReLU
MaxPool: 2 x 2
Flatten
FC: 36 -> 4
Softmax classification
```

The generated dataset has four simple pattern classes:

- vertical
- horizontal
- diag
- anti_diag

This is intentionally small and hardware-friendly. The next FPGA step can map
the same flow to modules: convolution, activation, pooling, fully connected
layer, and argmax.

## Run

```bash
python3 cnn_numpy.py
```

Optional shorter run:

```bash
python3 cnn_numpy.py --epochs 10
```

The script saves:

- `cnn_numpy_weights.npz`
- `cnn_numpy_predictions.png`

Training uses Xavier-style init, a lower default learning rate (`0.01`), and
global gradient clipping (`--grad-clip`, default `1.0`) for stable updates.

## Inference

After training, load the saved weights and run predictions:

```bash
python3 cnn_predict.py
```

Demo mode (default), two samples per class:

```bash
python3 cnn_predict.py --mode demo --samples-per-class 2
```

Evaluate on the held-out test split:

```bash
python3 cnn_predict.py --mode test --weights cnn_numpy_weights.npz
```
