# Training report: MNIST

30 fully connected ReLU networks, trained in December 2026 on MNIST with inputs in [0,1].
They replace all previous networks of these sizes, so that the whole series is trained in the same way.

- All 30 networks converge. Test accuracy is 96.6–97.4% with 50 neurons per layer and 96.0–98.1% with 200.
- There is little overfitting: training accuracy is 1.2–2.0 points above test accuracy.
- Accuracy does not improve with depth. The deepest network of width 200 (200x30) is the least accurate one, by about 1.5 points.

## Dataset

| | |
|---|---|
| Source | MNIST (`torchvision.datasets.MNIST`) |
| Inputs | 28x28 = 784 pixels, divided by 255 |
| Classes | 10 digits |
| Split | 55000 training and 5000 validation points (random, seed 42), the original 10000 test points |

The inputs have the same scale as `mnist_s100_scaled*.csv`.

## Configuration

| | |
|---|---|
| Architecture | `FCNet`: 784 inputs, N hidden layers of 50 or 200 ReLU neurons, 10 outputs (logits) |
| Hidden layers | 1–10, 12, 14, 18, 24, 30 |
| Loss | cross-entropy |
| Optimizer | Adam, learning rate 1e-3, no weight decay |
| Learning rate schedule | cosine, decreasing to 0 |
| Batch size | 128 |
| Epochs | 30 |
| Saved weights | those of the epoch with the lowest validation loss |
| Initialization | He uniform, zero biases |
| Augmentation | none |
| Seed | 42 |

The test data was not used for training, for choosing the settings or for choosing the epoch. The settings were compared on the validation data, with the networks 50x3, 200x3 and 200x14, when the weight decay was still 1e-5. Learning rates 1e-3 and 3e-4 were nearly equal.

### Changes from the previous networks

- **Consistent inputs.** The previous networks 200x1–200x8 were trained on standardized inputs (mean 0.1307, std 0.3081), but used with inputs in [0,1]. On these, their test accuracy was only 62–91%. For 200x9 and 200x10 in the branch `dev`, only the `.nnet` files were still of this kind.
- **No augmentation.** `Train_MNIST2.py` flipped the digits horizontally, also in the test data.
- **Validation set, He initialization.** Previously, the weights after the last epoch were saved, and the default initialization of PyTorch was used.

### Weight decay

The networks are trained without weight decay. The networks with 1–10, 12 and 14 layers trained with weight decay 1e-5 had about the same accuracy, but 7–14% of their weights were below 1e-6, down to about 1e-43: Adam shrinks the weights that do not affect the loss to almost 0. Now at most 0.005% are below 1e-6.
A consequence is that inputs which are irrelevant in the training data (e.g. pixels that are black in all images) keep weights close to their random initial values.

## Results

`mnist_WxN` has N hidden layers of W neurons. Accuracies are in %, the gap (training minus test accuracy) in percentage points.

| Network | Parameters | Best epoch | Train acc. | Val. acc. | Test acc. | Gap | Train loss | Val. loss | Test loss |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `mnist_50x1` | 39,760 | 19 | 99.1 | 97.0 | 97.2 | 2.0 | 0.04 | 0.10 | 0.09 |
| `mnist_50x2` | 42,310 | 12 | 99.2 | 96.8 | 97.2 | 2.0 | 0.03 | 0.11 | 0.10 |
| `mnist_50x3` | 44,860 | 9 | 99.1 | 96.7 | 97.2 | 1.9 | 0.03 | 0.12 | 0.09 |
| `mnist_50x4` | 47,410 | 7 | 98.9 | 96.6 | 97.1 | 1.8 | 0.04 | 0.11 | 0.10 |
| `mnist_50x5` | 49,960 | 8 | 98.9 | 97.0 | 97.1 | 1.7 | 0.04 | 0.12 | 0.11 |
| `mnist_50x6` | 52,510 | 10 | 99.2 | 97.3 | 97.3 | 1.8 | 0.03 | 0.11 | 0.09 |
| `mnist_50x7` | 55,060 | 10 | 99.2 | 97.0 | 97.3 | 1.8 | 0.03 | 0.11 | 0.11 |
| `mnist_50x8` | 57,610 | 9 | 99.0 | 96.8 | 97.4 | 1.6 | 0.04 | 0.12 | 0.10 |
| `mnist_50x9` | 60,160 | 8 | 98.7 | 96.5 | 96.8 | 1.9 | 0.04 | 0.13 | 0.11 |
| `mnist_50x10` | 62,710 | 7 | 98.4 | 96.5 | 96.8 | 1.6 | 0.05 | 0.12 | 0.11 |
| `mnist_50x12` | 67,810 | 12 | 98.9 | 96.8 | 97.0 | 1.9 | 0.04 | 0.12 | 0.12 |
| `mnist_50x14` | 72,910 | 12 | 99.0 | 97.0 | 97.2 | 1.8 | 0.04 | 0.11 | 0.11 |
| `mnist_50x18` | 83,110 | 14 | 98.8 | 96.4 | 96.9 | 1.9 | 0.04 | 0.15 | 0.13 |
| `mnist_50x24` | 98,410 | 11 | 98.2 | 96.5 | 96.6 | 1.6 | 0.06 | 0.15 | 0.14 |
| `mnist_50x30` | 113,710 | 21 | 98.5 | 96.4 | 96.9 | 1.6 | 0.06 | 0.16 | 0.13 |
| `mnist_200x1` | 159,010 | 13 | 99.9 | 97.8 | 98.0 | 1.9 | 0.01 | 0.08 | 0.07 |
| `mnist_200x2` | 199,210 | 7 | 99.7 | 97.8 | 97.9 | 1.8 | 0.01 | 0.08 | 0.07 |
| `mnist_200x3` | 239,410 | 6 | 99.3 | 97.4 | 97.9 | 1.4 | 0.02 | 0.09 | 0.08 |
| `mnist_200x4` | 279,610 | 6 | 99.3 | 97.6 | 97.6 | 1.7 | 0.02 | 0.09 | 0.09 |
| `mnist_200x5` | 319,810 | 9 | 99.8 | 98.0 | 98.1 | 1.7 | 0.01 | 0.08 | 0.08 |
| `mnist_200x6` | 360,010 | 6 | 99.3 | 97.6 | 97.6 | 1.7 | 0.02 | 0.08 | 0.08 |
| `mnist_200x7` | 400,210 | 5 | 99.1 | 97.4 | 97.7 | 1.4 | 0.03 | 0.09 | 0.08 |
| `mnist_200x8` | 440,410 | 8 | 99.1 | 97.6 | 97.6 | 1.5 | 0.03 | 0.09 | 0.10 |
| `mnist_200x9` | 480,610 | 7 | 99.3 | 97.8 | 97.8 | 1.5 | 0.02 | 0.07 | 0.08 |
| `mnist_200x10` | 520,810 | 7 | 99.1 | 97.4 | 97.5 | 1.5 | 0.03 | 0.10 | 0.09 |
| `mnist_200x12` | 601,210 | 11 | 99.5 | 97.7 | 97.6 | 1.9 | 0.02 | 0.10 | 0.10 |
| `mnist_200x14` | 681,610 | 16 | 99.8 | 98.1 | 98.0 | 1.9 | 0.01 | 0.10 | 0.12 |
| `mnist_200x18` | 842,410 | 17 | 99.7 | 97.7 | 98.0 | 1.8 | 0.01 | 0.11 | 0.11 |
| `mnist_200x24` | 1,083,610 | 22 | 99.3 | 97.6 | 97.9 | 1.4 | 0.03 | 0.11 | 0.11 |
| `mnist_200x30` | 1,324,810 | 28 | 97.2 | 95.9 | 96.0 | 1.2 | 0.11 | 0.16 | 0.16 |

- **Small differences are mostly noise.** There is one seed per network, so differences of a few tenths of a point between networks mean little.

## Files

All networks are in `data/models/mnist`, each in three formats:

| Format | Created with |
|---|---|
| `.pth` | `data/scripts/models/train_mnist.py` |
| `.nnet` | `data/scripts/models/pytorch2nnet.py`; input bounds 0 and 1, no further normalization |
| `.onnx` | `python_scripts/convert_pth_to_onnx.py`; opset 15, batch size 1 |

The outputs of the formats were compared on test points (`.nnet`: all 10000, `.onnx`: 1000 random ones). They differ by at most 2e-03 (`.nnet`) and 2e-04 (`.onnx`), which is rounding. The predicted classes are the same on all of them.

## Reproducing

From the root of the repository:

```sh
# All networks, or only selected ones
python data/scripts/models/train_mnist.py
python data/scripts/models/train_mnist.py --hidden-sizes 50 --num-layers 12 14

PYTHONPATH=. python data/scripts/models/pytorch2nnet.py mnist --num-layers 1 2 3 4 5 6 7 8 9 10 12 14 18 24 30
python python_scripts/convert_pth_to_onnx.py data/models/mnist --overwrite --verify --tol 1e-3
```

The networks were trained on a CPU (one thread per network) with PyTorch 2.12.0; other versions or hardware may give slightly different weights.
