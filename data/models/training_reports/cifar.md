# Training report: CIFAR-10

30 fully connected ReLU networks, trained in December 2026 on CIFAR-10 with inputs in [0,1].
They replace all previous networks of these sizes, so that the whole series is trained in the same way.

- All 30 networks converge. Test accuracy is 40–46% with 50 neurons per layer and 49–53% with 200 (guessing gives 10%). Fully connected networks of this size are not expected to do much better on this task.
- There is almost no overfitting: training accuracy is at most 5 points above test accuracy.
- Accuracy does not improve with depth beyond about 4 layers. It decreases slowly in the deeper networks, to 40% (50x30) and 49% (200x30).
- **The networks of width 50 are less accurate than most of the previous ones** (44–50%, for those trained on [0,1]). This is the price of the augmentation, see below.

## Dataset

| | |
|---|---|
| Source | CIFAR-10 (`torchvision.datasets.CIFAR10`) |
| Inputs | 3x32x32 = 3072 values (all red, then all green, then all blue), divided by 255 |
| Classes | 0 airplane, 1 automobile, 2 bird, 3 cat, 4 deer, 5 dog, 6 frog, 7 horse, 8 ship, 9 truck |
| Split | 45000 training and 5000 validation points (random, seed 42), the original 10000 test points |

The inputs have the same scale as `cifar_s100_scaled*.csv` in the branch `dev`.

## Configuration

| | |
|---|---|
| Architecture | `FCNet`: 3072 inputs, N hidden layers of 50 or 200 ReLU neurons, 10 outputs (logits) |
| Hidden layers | 1–10, 12, 14, 18, 24, 30 |
| Loss | cross-entropy |
| Optimizer | Adam, learning rate 3e-4, no weight decay |
| Learning rate schedule | cosine, decreasing to 0 |
| Batch size | 128 |
| Epochs | 50 |
| Saved weights | those of the epoch with the lowest validation loss |
| Initialization | He uniform, zero biases |
| Augmentation | training data only: random shifts by up to 4 pixels, random horizontal flips |
| Seed | 42 |

The test data was not used for training, for choosing the settings or for choosing the epoch. The settings were compared on the validation data, with the networks 50x3, 200x3 and 200x14, when the weight decay was still 1e-5. Learning rate 3e-4 was better than 1e-3 for all three.

### Changes from the previous networks

- **Consistent inputs.** The previous networks 50x5, 200x8 and 200x14 were trained on standardized inputs, but used with inputs in [0,1], where their test accuracy was 25–32%.
- **Less overfitting.** The other previous networks of width 200 with 2 or more layers reached 73–90% on the training data, but 48–53% on the test data, with a test loss of 1.5–2.7. The new ones have a similar accuracy with a test loss of 1.3–1.4.
- **Validation set, He initialization, no augmentation of the test data.**

### Weight decay

The networks are trained without weight decay. The networks with 1–10, 12 and 14 layers trained with weight decay 1e-5 had about the same accuracy, but 7–24% of their weights were below 1e-6, down to about 1e-43: Adam shrinks the weights that do not affect the loss to almost 0. Now at most 0.006% are below 1e-6.
A consequence is that inputs which are irrelevant in the training data keep weights close to their random initial values.

### Alternative without augmentation

Without augmentation, and with weight decay 1e-3, the networks are more accurate, but overfit more. It was not used, to limit the overfitting and to keep one recipe for all sizes. Accuracies in %:

| Network | With augmentation: train / val. | Without: train / val. |
|---|--:|--:|
| 50x2 | 45.9 / 45.9 | 51.5 / 47.8 |
| 50x10 | 45.4 / 45.0 | 52.7 / 47.8 |
| 200x4 | 55.1 / 53.1 | 65.6 / 54.8 |

To train such networks: `train_cifar.py --no-augment --weight-decay 1e-3`.

## Results

`cifar_WxN` has N hidden layers of W neurons. Accuracies are in %, the gap (training minus test accuracy) in percentage points. The training accuracy is measured without augmentation.

| Network | Parameters | Best epoch | Train acc. | Val. acc. | Test acc. | Gap | Train loss | Val. loss | Test loss |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `cifar_50x1` | 154,160 | 47 | 45.0 | 45.2 | 45.1 | -0.1 | 1.56 | 1.58 | 1.56 |
| `cifar_50x2` | 156,710 | 50 | 45.9 | 45.9 | 45.9 | -0.0 | 1.52 | 1.54 | 1.52 |
| `cifar_50x3` | 159,260 | 50 | 45.0 | 44.4 | 44.8 | 0.2 | 1.54 | 1.56 | 1.55 |
| `cifar_50x4` | 161,810 | 41 | 45.2 | 44.2 | 44.7 | 0.5 | 1.53 | 1.56 | 1.54 |
| `cifar_50x5` | 164,360 | 41 | 45.6 | 45.6 | 45.2 | 0.4 | 1.51 | 1.54 | 1.53 |
| `cifar_50x6` | 166,910 | 46 | 44.2 | 44.4 | 44.1 | 0.2 | 1.55 | 1.56 | 1.55 |
| `cifar_50x7` | 169,460 | 45 | 45.0 | 44.1 | 44.5 | 0.6 | 1.53 | 1.54 | 1.54 |
| `cifar_50x8` | 172,010 | 42 | 44.7 | 43.9 | 44.1 | 0.6 | 1.54 | 1.56 | 1.56 |
| `cifar_50x9` | 174,560 | 47 | 44.5 | 45.0 | 43.9 | 0.6 | 1.54 | 1.56 | 1.55 |
| `cifar_50x10` | 177,110 | 45 | 45.4 | 45.0 | 45.2 | 0.2 | 1.52 | 1.54 | 1.53 |
| `cifar_50x12` | 182,210 | 43 | 42.9 | 42.2 | 42.5 | 0.4 | 1.58 | 1.61 | 1.59 |
| `cifar_50x14` | 187,310 | 41 | 43.6 | 43.0 | 42.7 | 0.9 | 1.57 | 1.60 | 1.59 |
| `cifar_50x18` | 197,510 | 42 | 42.0 | 42.4 | 41.6 | 0.4 | 1.60 | 1.62 | 1.61 |
| `cifar_50x24` | 212,810 | 47 | 41.8 | 40.9 | 41.5 | 0.3 | 1.60 | 1.62 | 1.61 |
| `cifar_50x30` | 228,110 | 47 | 39.4 | 39.5 | 39.5 | -0.1 | 1.65 | 1.67 | 1.65 |
| `cifar_200x1` | 616,610 | 44 | 49.9 | 50.1 | 48.9 | 1.0 | 1.43 | 1.44 | 1.44 |
| `cifar_200x2` | 656,810 | 47 | 52.4 | 51.7 | 51.2 | 1.2 | 1.34 | 1.37 | 1.37 |
| `cifar_200x3` | 697,010 | 50 | 54.0 | 52.4 | 52.0 | 2.0 | 1.29 | 1.35 | 1.35 |
| `cifar_200x4` | 737,210 | 46 | 55.1 | 53.1 | 53.0 | 2.0 | 1.26 | 1.33 | 1.33 |
| `cifar_200x5` | 777,410 | 49 | 56.0 | 54.1 | 52.5 | 3.5 | 1.23 | 1.31 | 1.33 |
| `cifar_200x6` | 817,610 | 50 | 55.6 | 52.0 | 52.6 | 3.1 | 1.24 | 1.35 | 1.34 |
| `cifar_200x7` | 857,810 | 48 | 55.9 | 52.8 | 52.4 | 3.5 | 1.22 | 1.34 | 1.34 |
| `cifar_200x8` | 898,010 | 45 | 55.6 | 51.9 | 51.5 | 4.2 | 1.23 | 1.36 | 1.36 |
| `cifar_200x9` | 938,210 | 47 | 55.6 | 52.4 | 51.6 | 4.0 | 1.23 | 1.35 | 1.37 |
| `cifar_200x10` | 978,410 | 50 | 56.0 | 51.9 | 52.0 | 3.9 | 1.22 | 1.36 | 1.37 |
| `cifar_200x12` | 1,058,810 | 49 | 55.3 | 50.9 | 50.8 | 4.5 | 1.23 | 1.38 | 1.38 |
| `cifar_200x14` | 1,139,210 | 48 | 54.9 | 51.1 | 50.7 | 4.2 | 1.25 | 1.38 | 1.39 |
| `cifar_200x18` | 1,300,010 | 45 | 53.1 | 50.1 | 50.2 | 2.9 | 1.30 | 1.40 | 1.41 |
| `cifar_200x24` | 1,541,210 | 44 | 51.7 | 49.0 | 49.0 | 2.8 | 1.34 | 1.43 | 1.42 |
| `cifar_200x30` | 1,782,410 | 48 | 50.1 | 48.9 | 49.0 | 1.1 | 1.40 | 1.46 | 1.45 |

- **Small differences are mostly noise.** There is one seed per network, so differences of about 1 point between networks mean little.

## Files

All networks are in `data/models/cifar10`, each in three formats:

| Format | Created with |
|---|---|
| `.pth` | `data/scripts/models/train_cifar.py` |
| `.nnet` | `data/scripts/models/pytorch2nnet.py`; input bounds 0 and 1, no further normalization |
| `.onnx` | `python_scripts/convert_pth_to_onnx.py`; opset 15, batch size 1 |

The outputs of the formats were compared on test points (`.nnet`: all 10000, `.onnx`: 1000 random ones). They differ by at most 3e-04 (`.nnet`) and 8e-05 (`.onnx`), which is rounding. The predicted classes are the same, except for one point each with 50x9 and 50x12, where `.pth` and `.nnet` disagree because two classes are practically tied.

In the branch `dev`, the CIFAR networks are in `data/models/cifar` instead.

## Reproducing

From the root of the repository:

```sh
# All networks, or only selected ones
python data/scripts/models/train_cifar.py
python data/scripts/models/train_cifar.py --hidden-sizes 50 --num-layers 12 14

PYTHONPATH=. python data/scripts/models/pytorch2nnet.py cifar --num-layers 1 2 3 4 5 6 7 8 9 10 12 14 18 24 30
python python_scripts/convert_pth_to_onnx.py data/models/cifar10 --overwrite --verify --tol 1e-3
```

The networks were trained on a CPU (one thread per network) with PyTorch 2.12.0; other versions or hardware may give slightly different weights.
