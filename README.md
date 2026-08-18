# MLP From Scratch — KMNIST Classification

A multi-layer perceptron implemented **entirely with NumPy** — forward pass, backpropagation,
and gradient descent are all hand-written, with no deep learning framework (no PyTorch/TensorFlow).

## Why from scratch

The goal was to actually understand backpropagation and gradient-based training, not just call
`.fit()`. Every activation function (sigmoid, tanh, ReLU, softmax) and its derivative, the
forward pass, and the backward pass are implemented manually in the `MLP` class.

## What's in the notebook

1. **Exploratory analysis** — PCA and t-SNE visualization of the 784-dimensional KMNIST (Japanese
   character) dataset before training, to check whether the classes are linearly separable
   (they aren't — which motivates using a non-linear network).
2. **MLP class** — configurable architecture (list of layer sizes + activation per layer),
   manual forward/backward propagation, cross-entropy loss.
3. **Hyperparameter search** — multiple architectures (`[64]`, `[128, 64]`) × multiple learning
   rates, trained with mini-batch gradient descent, compared via train/validation loss curves.
4. **Final evaluation** — best model evaluated on held-out test data, plus inference on
   completely new hand-picked images.

## Run it

Open `mlp_kmnist.ipynb` in Jupyter/Colab. Requires the KMNIST `.npz` files (train/test
images and labels) in the working directory — see the [official KMNIST repo](https://github.com/rois-codh/kmnist)
for the download.

```bash
pip install numpy matplotlib scikit-learn seaborn pillow
```

## Full report

See `report.docx` for the complete write-up, including the theoretical analysis (why softmax +
cross-entropy, why mini-batches, why normalize inputs, what overfitting looks like when trained
for too many epochs, etc.).

## Tech stack

Python, NumPy, scikit-learn (PCA/t-SNE/preprocessing only — not for the model itself), Matplotlib
