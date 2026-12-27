# Training report: obesity

24 fully connected ReLU networks, trained in December 2026 on the obesity dataset with all features scaled to [0,1].
They replace the previous networks, which were trained on z-scored data.

- All 24 networks converge, with a test accuracy of 70–79% (always predicting the most common class gives 18%).
- Accuracy does not improve with depth: one hidden layer does as well as any deeper network.
- Some overfitting remains: training accuracy is 4–12 points above test accuracy.

## Dataset

| | |
|---|---|
| Source | `obesity_level.csv`, the original dataset with 2111 points (not in this repository) |
| Training file | `data/datasets/obesity/obesity_all.csv` |
| Inputs | 15 features; `Weight` is left out, as in the previous networks |
| Classes | 7 (`NObeyesdad`) |
| Encoding | categorical features and the class are indices in alphabetical order |
| Scaling | min-max per feature, with bounds from the full dataset, as for heart_attack |
| Split | 70/10/20: 1477 training, 211 validation, 423 test points (random, seed 42) |

Classes: 0 Insufficient_Weight, 1 Normal_Weight, 2 Obesity_Type_I, 3 Obesity_Type_II, 4 Obesity_Type_III, 5 Overweight_Level_I, 6 Overweight_Level_II.

The scaling bounds include the validation and test points. The dataset also has 24 duplicated points, so 5 test points also occur in the training or validation data. Leaving them out changes the test accuracies by at most 0.4 points.

### Sample files

`obesity_s100_scaled.csv` (100 points), `_long` (20), `_short` (8) and `_smoke` (1) contain the same samples, in the same order, as the files of the same names in the branch `dev`, but scaled to [0,1] instead of z-scored.

- Of the 100 points, 67 are training, 7 validation and 26 test points, so accuracy on this file is not a test accuracy.
- The 100 points contain 95 distinct ones, as in `dev`.
- **Do not mix versions:** these networks need the [0,1] files, and the previous networks need the z-scored ones. Neuron activations computed with the previous networks are not valid for these networks.

## Configuration

| | |
|---|---|
| Architecture | `FCNet`: 15 inputs, N hidden layers of 50 or 200 ReLU neurons, 7 outputs (logits) |
| Hidden layers | 1–10, 12, 14 |
| Loss | cross-entropy |
| Optimizer | Adam, learning rate 1e-3, weight decay 1e-4 |
| Batch size | 16 |
| Epochs | at most 300; stops after 30 epochs without a lower validation loss |
| Saved weights | those of the epoch with the lowest validation loss |
| Initialization | He uniform, zero biases |
| Seed | 42 |

Learning rate, weight decay and batch size are those of the previous networks. The changes are:

- **More data.** The previous file had only 528 of the 2111 points, of which 422 were used for training. Those networks overfit: most reached about 100% training accuracy, but 58–77% on their own 106 test points.
- **Validation set and early stopping.** Previously, the weights after 100 epochs were saved, with no validation set.
- **He initialization.** With PyTorch's default, 50x9, 50x10 and 200x10 did not learn at all and stayed at about 16% accuracy.

## Results

`obesity_WxN` has N hidden layers of W neurons. Accuracies are in %, the gap (training minus test accuracy) in percentage points.

| Network | Parameters | Best epoch | Train acc. | Val. acc. | Test acc. | Gap | Train loss | Val. loss | Test loss |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `obesity_50x1` | 1,157 | 211 | 83.0 | 77.7 | 77.5 | 5.5 | 0.52 | 0.79 | 0.75 |
| `obesity_50x2` | 3,707 | 55 | 84.8 | 74.4 | 76.4 | 8.4 | 0.47 | 0.81 | 0.81 |
| `obesity_50x3` | 6,257 | 33 | 87.3 | 76.8 | 76.1 | 11.2 | 0.42 | 0.79 | 0.80 |
| `obesity_50x4` | 8,807 | 19 | 81.9 | 71.6 | 75.9 | 6.0 | 0.56 | 0.79 | 0.78 |
| `obesity_50x5` | 11,357 | 22 | 86.9 | 77.7 | 78.0 | 8.9 | 0.41 | 0.71 | 0.77 |
| `obesity_50x6` | 13,907 | 14 | 82.7 | 73.5 | 75.4 | 7.3 | 0.51 | 0.77 | 0.76 |
| `obesity_50x7` | 16,457 | 12 | 81.7 | 70.6 | 75.9 | 5.8 | 0.55 | 0.79 | 0.72 |
| `obesity_50x8` | 19,007 | 11 | 79.0 | 72.0 | 70.0 | 9.0 | 0.60 | 0.77 | 0.91 |
| `obesity_50x9` | 21,557 | 14 | 81.8 | 75.8 | 75.2 | 6.6 | 0.50 | 0.72 | 0.86 |
| `obesity_50x10` | 24,107 | 11 | 76.1 | 70.6 | 71.2 | 4.9 | 0.65 | 0.85 | 0.87 |
| `obesity_50x12` | 29,207 | 15 | 84.6 | 73.9 | 74.5 | 10.1 | 0.49 | 0.75 | 0.84 |
| `obesity_50x14` | 34,307 | 17 | 84.5 | 72.0 | 76.4 | 8.1 | 0.47 | 0.83 | 0.76 |
| `obesity_200x1` | 4,607 | 113 | 88.4 | 76.3 | 78.7 | 9.6 | 0.40 | 0.73 | 0.70 |
| `obesity_200x2` | 44,807 | 22 | 88.6 | 79.1 | 78.0 | 10.6 | 0.37 | 0.73 | 0.75 |
| `obesity_200x3` | 85,007 | 8 | 81.8 | 76.8 | 77.1 | 4.7 | 0.54 | 0.77 | 0.74 |
| `obesity_200x4` | 125,207 | 5 | 78.9 | 74.4 | 73.0 | 5.9 | 0.58 | 0.74 | 0.73 |
| `obesity_200x5` | 165,407 | 7 | 81.8 | 78.2 | 75.2 | 6.6 | 0.50 | 0.71 | 0.74 |
| `obesity_200x6` | 205,607 | 8 | 82.3 | 76.8 | 74.5 | 7.8 | 0.48 | 0.75 | 0.81 |
| `obesity_200x7` | 245,807 | 11 | 87.3 | 75.4 | 78.7 | 8.5 | 0.36 | 0.80 | 0.81 |
| `obesity_200x8` | 286,007 | 9 | 83.5 | 72.5 | 77.1 | 6.4 | 0.46 | 0.77 | 0.79 |
| `obesity_200x9` | 326,207 | 6 | 78.3 | 72.0 | 74.2 | 4.1 | 0.62 | 0.79 | 0.77 |
| `obesity_200x10` | 366,407 | 8 | 81.2 | 71.6 | 74.0 | 7.2 | 0.56 | 0.77 | 0.83 |
| `obesity_200x12` | 446,807 | 11 | 80.8 | 72.5 | 73.3 | 7.5 | 0.59 | 0.78 | 0.85 |
| `obesity_200x14` | 527,207 | 23 | 87.5 | 75.8 | 75.4 | 12.1 | 0.39 | 0.76 | 0.94 |

- **Small differences are mostly noise.** The table shows one seed per network and the test set has 423 points, so gaps of 2–4 points between networks mean little.
- **The deepest networks learn reliably.** Networks with 10, 12 and 14 layers were also trained with two other seeds: none collapsed, with test accuracies of 70–77%.
- **200x14 has the highest test loss**, although its accuracy is similar to the others.
- **Many weights are tiny.** 2–10% of the weights of each network are below 1e-6, down to about 1e-43. The likely cause is the weight decay, which had this effect on the image networks. Setting these weights to 0 does not change the predicted class of any of the 2111 points.

## Files

All networks are in `data/models/obesity`, each in three formats:

| Format | Created with |
|---|---|
| `.pth` | `data/scripts/models/train_obesity.py` |
| `.nnet` | `data/scripts/models/pytorch2nnet.py`; input bounds 0 and 1, no further normalization |
| `.onnx` | `python_scripts/convert_pth_to_onnx.py`; opset 15, batch size 1 |

The formats were compared on all 2111 points. The outputs differ by about 1e-5 (`.onnx`) and 1e-4 (`.nnet`) at most, and the predicted classes are the same with one exception: for 200x12, `.pth` and `.onnx` disagree on row 1598 of `obesity_all.csv` (counting from 0), where classes 2 and 6 are tied up to 1e-6. This point is not in the sample files.

The previous networks and z-scored datasets are in the `backup_zscored` directories of `data/models/obesity` and `data/datasets/obesity`.

## Reproducing

From the root of the repository:

```sh
# Datasets; the directory must contain the original obesity_level.csv and obesity_test_data_noWeight.csv
python data/scripts/models/normalize_obesity.py <directory>

# All networks, or only selected ones
python data/scripts/models/train_obesity.py
python data/scripts/models/train_obesity.py --hidden-sizes 50 --num-layers 12 14

# .nnet of all networks
PYTHONPATH=. python data/scripts/models/pytorch2nnet.py obesity

# .onnx of all networks, compared with the .pth on the whole dataset
python python_scripts/convert_pth_to_onnx.py data/models/obesity --overwrite --verify --dataset data/datasets/obesity/obesity_all.csv --samples 0
```

The networks were trained on a CPU with PyTorch 2.12.0; other versions or hardware may give slightly different weights.
