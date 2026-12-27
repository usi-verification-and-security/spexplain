# Training report: GTSRB

30 fully connected ReLU networks, trained in December 2026 on GTSRB (German traffic signs) with inputs in [0,1].
They replace all previous networks of these sizes.

- All 30 networks converge. Test accuracy is 67–80% with 50 neurons per layer and 74–83% with 200.
- **The previous networks did not match the datasets.** They got only 3–13% of the points in `gtsrb_s100_scaled.csv` right.
- **There is overfitting at every depth:** training accuracy is 13–23 points above test accuracy.
- Accuracy does not improve with depth. The best networks have 1 or 2 layers, or are within the noise of these. With width 50, accuracy drops to 72%, 69% and 67% with 18, 24 and 30 layers.

## Dataset

| | |
|---|---|
| Source | GTSRB (`torchvision.datasets.GTSRB`) |
| Inputs | images resized to 32x32; 3072 values (all red, then all green, then all blue), divided by 255 |
| Classes | 43 traffic signs |
| Split | 23880 training and 2760 validation points, the original 12630 test points |

- **The validation data consists of whole tracks.** The training data has 30 almost identical images of each physical sign (a track). With a random split, the validation data would be nearly the same as the training data. About 10% of the tracks of each class are used.
- The inputs have the same scale as `gtsrb_s100_scaled*.csv` in the branch `dev`.

## Configuration

| | |
|---|---|
| Architecture | `FCNet`: 3072 inputs, N hidden layers of 50 or 200 ReLU neurons, 43 outputs (logits) |
| Hidden layers | 1–10, 12, 14, 18, 24, 30 |
| Loss | cross-entropy |
| Optimizer | Adam, learning rate 3e-4, no weight decay |
| Learning rate schedule | cosine, decreasing to 0 |
| Batch size | 128 |
| Epochs | 60 |
| Saved weights | those of the epoch with the lowest validation loss |
| Initialization | He uniform, zero biases |
| Augmentation | none |
| Seed | 42 |

The test data was not used for training, for choosing the settings or for choosing the epoch. The settings were compared on the validation data, with the networks 50x3, 200x3 and 200x14, when the weight decay was still 1e-5.

Augmentation (rotations by up to 10 degrees, shifts and zooms by up to 10%, changes of brightness and contrast by up to 30%) was tried to reduce the overfitting, but lowered the validation accuracy by 14–28 points.

### Changes from the previous networks

- **Inputs in [0,1].** The previous networks were trained on standardized inputs, but used with inputs in [0,1].
- **Whole signs.** `Train_GTSRB2.py` did not resize the images, but took random 32x32 crops, which often miss a part of the sign.
- **No flips.** They change the meaning of some signs, e.g. "turn left" and "turn right".
- **Validation set, He initialization, no augmentation of the test data.**

### Weight decay

The networks are trained without weight decay. The networks with 1–10, 12 and 14 layers trained with weight decay 1e-5 had about the same accuracy, but 1–6% of their weights were below 1e-6, down to about 1e-43: Adam shrinks the weights that do not affect the loss to almost 0. Now at most 0.004% are below 1e-6.
A consequence is that inputs which are irrelevant in the training data keep weights close to their random initial values.

## Results

`gtsrb_WxN` has N hidden layers of W neurons. Accuracies are in %, the gap (training minus test accuracy) in percentage points.

| Network | Parameters | Best epoch | Train acc. | Val. acc. | Test acc. | Gap | Train loss | Val. loss | Test loss |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `gtsrb_50x1` | 155,843 | 53 | 92.7 | 80.7 | 79.8 | 12.8 | 0.41 | 0.76 | 0.90 |
| `gtsrb_50x2` | 158,393 | 49 | 94.5 | 83.0 | 80.2 | 14.4 | 0.28 | 0.71 | 0.94 |
| `gtsrb_50x3` | 160,943 | 53 | 94.0 | 83.6 | 79.4 | 14.5 | 0.28 | 0.74 | 1.03 |
| `gtsrb_50x4` | 163,493 | 40 | 93.8 | 84.6 | 79.4 | 14.3 | 0.28 | 0.62 | 1.06 |
| `gtsrb_50x5` | 166,043 | 24 | 92.2 | 81.6 | 78.9 | 13.2 | 0.32 | 0.69 | 1.02 |
| `gtsrb_50x6` | 168,593 | 37 | 92.8 | 81.5 | 76.0 | 16.8 | 0.29 | 0.85 | 1.28 |
| `gtsrb_50x7` | 171,143 | 34 | 91.9 | 79.1 | 74.3 | 17.5 | 0.32 | 0.89 | 1.29 |
| `gtsrb_50x8` | 173,693 | 28 | 93.1 | 83.2 | 77.6 | 15.5 | 0.28 | 0.79 | 1.21 |
| `gtsrb_50x9` | 176,243 | 50 | 91.8 | 81.0 | 75.2 | 16.5 | 0.31 | 0.83 | 1.37 |
| `gtsrb_50x10` | 178,793 | 19 | 86.3 | 79.1 | 71.7 | 14.6 | 0.48 | 0.81 | 1.35 |
| `gtsrb_50x12` | 183,893 | 55 | 93.7 | 83.3 | 77.4 | 16.3 | 0.24 | 0.68 | 1.27 |
| `gtsrb_50x14` | 188,993 | 29 | 89.3 | 75.8 | 72.1 | 17.2 | 0.36 | 1.07 | 1.26 |
| `gtsrb_50x18` | 199,193 | 24 | 87.1 | 79.3 | 71.5 | 15.6 | 0.43 | 0.86 | 1.25 |
| `gtsrb_50x24` | 214,493 | 34 | 88.1 | 74.4 | 69.4 | 18.7 | 0.40 | 1.20 | 1.68 |
| `gtsrb_50x30` | 229,793 | 34 | 85.4 | 72.0 | 67.4 | 18.0 | 0.47 | 1.12 | 1.50 |
| `gtsrb_200x1` | 623,243 | 32 | 96.8 | 84.7 | 82.5 | 14.2 | 0.21 | 0.65 | 0.87 |
| `gtsrb_200x2` | 663,443 | 13 | 94.6 | 86.0 | 81.0 | 13.6 | 0.28 | 0.68 | 0.89 |
| `gtsrb_200x3` | 703,643 | 17 | 96.9 | 85.8 | 80.7 | 16.3 | 0.15 | 0.63 | 1.01 |
| `gtsrb_200x4` | 743,843 | 10 | 94.8 | 84.8 | 79.7 | 15.1 | 0.23 | 0.68 | 0.96 |
| `gtsrb_200x5` | 784,043 | 5 | 87.6 | 80.7 | 74.0 | 13.5 | 0.44 | 0.85 | 1.07 |
| `gtsrb_200x6` | 824,243 | 14 | 97.5 | 84.8 | 81.0 | 16.5 | 0.11 | 0.67 | 1.11 |
| `gtsrb_200x7` | 864,443 | 6 | 91.1 | 80.1 | 76.0 | 15.1 | 0.32 | 0.89 | 1.03 |
| `gtsrb_200x8` | 904,643 | 7 | 92.4 | 82.0 | 77.3 | 15.1 | 0.26 | 0.70 | 1.05 |
| `gtsrb_200x9` | 944,843 | 10 | 96.1 | 81.5 | 78.0 | 18.1 | 0.15 | 0.74 | 1.05 |
| `gtsrb_200x10` | 985,043 | 11 | 97.0 | 82.6 | 77.3 | 19.6 | 0.11 | 0.90 | 1.16 |
| `gtsrb_200x12` | 1,065,443 | 13 | 96.4 | 84.1 | 77.4 | 19.0 | 0.12 | 0.87 | 1.05 |
| `gtsrb_200x14` | 1,145,843 | 22 | 97.9 | 80.8 | 75.7 | 22.2 | 0.08 | 0.80 | 1.21 |
| `gtsrb_200x18` | 1,306,643 | 20 | 97.3 | 81.7 | 74.5 | 22.8 | 0.09 | 0.86 | 1.32 |
| `gtsrb_200x24` | 1,547,843 | 22 | 96.4 | 80.9 | 77.4 | 19.0 | 0.12 | 0.87 | 1.09 |
| `gtsrb_200x30` | 1,789,043 | 28 | 96.9 | 85.0 | 77.3 | 19.6 | 0.10 | 0.70 | 1.12 |

- **Small differences are mostly noise.** There is one seed per network, and networks with similar depths differ by up to about 7 points without any trend.
- **The test loss tends to increase with depth**, i.e. the wrong predictions of the deeper networks are more confident.

## Files

All networks are in `data/models/gtsrb`, each in three formats:

| Format | Created with |
|---|---|
| `.pth` | `data/scripts/models/train_gtsrb.py` |
| `.nnet` | `data/scripts/models/pytorch2nnet.py`; input bounds 0 and 1, no further normalization |
| `.onnx` | `python_scripts/convert_pth_to_onnx.py`; opset 15, batch size 1 |

The outputs of the formats were compared on test points (`.nnet`: all 12630, `.onnx`: 1000 random ones). They differ by at most 2e-03 (`.nnet`) and 8e-04 (`.onnx`), which is rounding. The predicted classes are the same, except for one point each with 50x1, 50x9, 50x18 and 200x18, and two points with 50x24, where `.pth` and `.nnet` disagree because two classes are practically tied.

## Reproducing

From the root of the repository:

```sh
# All networks, or only selected ones
python data/scripts/models/train_gtsrb.py
python data/scripts/models/train_gtsrb.py --hidden-sizes 50 --num-layers 12 14

PYTHONPATH=. python data/scripts/models/pytorch2nnet.py gtsrb --num-layers 1 2 3 4 5 6 7 8 9 10 12 14 18 24 30
python python_scripts/convert_pth_to_onnx.py data/models/gtsrb --overwrite --verify --tol 1e-3
```

The networks were trained on a CPU (one thread per network) with PyTorch 2.12.0; other versions or hardware may give slightly different weights.

The first run stores the resized images in `<data root>/gtsrb/resized_32x32.pt`, as reading the original files is slow.
