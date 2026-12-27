# Training report: heart attack

21 fully connected ReLU networks with a single output, trained on the heart attack dataset with all features scaled to [0,1].
They were **not retrained**: they are the networks of the branch `dev`, trained in January and February 2026. They replace the networks that were in this branch, which were trained on unscaled inputs.

- All networks learn the task, with a test accuracy of 70–85% (always predicting the most common class gives about 55%).
- **All but the smallest networks overfit clearly:** most reach 98–100% on the training data, and the test loss is up to 6.9.
- The dataset is very small: the test data has only 61 points, so one point is 1.6%. Differences between the networks mean little.

## Dataset

| | |
|---|---|
| Training file | `data/datasets/heart_attack/heart_attack_full.csv`, 303 points (not scaled; the script scaled them) |
| Inputs | 13 features |
| Classes | 2 (`output`: 0 or 1) |
| Scaling | min-max per feature, with bounds from the full dataset, as in `heart_attack_*_scaled.csv` |
| Split | 80/20: 242 training and 61 test points (random, seed 42) |

## Configuration

As in the script `Train_HeartAttack.py`, which is now replaced by `train_heart_attack.py` but is still in the git history. The files of the networks do not record these settings.

| | |
|---|---|
| Architecture | `FCNetBinary`: 13 inputs, N hidden layers of 50 or 200 ReLU neurons, 1 output (class 1 if positive) |
| Hidden layers | 1–10, and 12 for width 50 |
| Loss | binary cross-entropy |
| Optimizer | Adam, learning rate 1e-3, weight decay 1e-6 |
| Batch size | 16 |
| Epochs | 100, the weights after the last one are saved; no validation set |
| Initialization | Xavier uniform, biases 0.01 |
| Small weights | the script sets weights below 1e-30 to 0, but this is only the case in 50x12; the other networks probably come from an earlier version |

## Results

`heart_attack_WxN` has N hidden layers of W neurons. Accuracies are in %, the gap (training minus test accuracy) in percentage points.

| Network | Parameters | Train acc. | Test acc. | Gap | Train loss | Test loss |
|---|--:|--:|--:|--:|--:|--:|
| `heart_attack_50x1` | 751 | 88.0 | 85.2 | 2.8 | 0.32 | 0.36 |
| `heart_attack_50x2` | 3,301 | 96.7 | 78.7 | 18.0 | 0.13 | 0.42 |
| `heart_attack_50x3` | 5,851 | 98.3 | 82.0 | 16.4 | 0.05 | 0.75 |
| `heart_attack_50x4` | 8,401 | 100.0 | 78.7 | 21.3 | 0.01 | 1.23 |
| `heart_attack_50x5` | 10,951 | 99.6 | 78.7 | 20.9 | 0.01 | 1.43 |
| `heart_attack_50x6` | 13,501 | 99.6 | 77.0 | 22.5 | 0.03 | 1.17 |
| `heart_attack_50x7` | 16,051 | 100.0 | 70.5 | 29.5 | 0.00 | 2.43 |
| `heart_attack_50x8` | 18,601 | 100.0 | 73.8 | 26.2 | 0.02 | 1.42 |
| `heart_attack_50x9` | 21,151 | 98.8 | 73.8 | 25.0 | 0.05 | 1.29 |
| `heart_attack_50x10` | 23,701 | 100.0 | 75.4 | 24.6 | 0.00 | 2.62 |
| `heart_attack_50x12` | 28,801 | 98.8 | 77.0 | 21.7 | 0.03 | 1.37 |
| `heart_attack_200x1` | 3,001 | 90.1 | 78.7 | 11.4 | 0.25 | 0.36 |
| `heart_attack_200x2` | 43,201 | 99.2 | 83.6 | 15.6 | 0.04 | 0.70 |
| `heart_attack_200x3` | 83,401 | 100.0 | 82.0 | 18.0 | 0.00 | 1.32 |
| `heart_attack_200x4` | 123,601 | 100.0 | 80.3 | 19.7 | 0.00 | 2.42 |
| `heart_attack_200x5` | 163,801 | 100.0 | 82.0 | 18.0 | 0.00 | 1.57 |
| `heart_attack_200x6` | 204,001 | 100.0 | 77.0 | 23.0 | 0.00 | 2.60 |
| `heart_attack_200x7` | 244,201 | 100.0 | 73.8 | 26.2 | 0.00 | 4.68 |
| `heart_attack_200x8` | 284,401 | 100.0 | 78.7 | 21.3 | 0.00 | 3.67 |
| `heart_attack_200x9` | 324,601 | 99.2 | 80.3 | 18.8 | 0.01 | 2.55 |
| `heart_attack_200x10` | 364,801 | 100.0 | 77.0 | 23.0 | 0.00 | 6.93 |

**Many weights are tiny.** 1–16% of the weights of each network are below 1e-6; the smallest are about 1e-41. Only in 50x12 are the weights below 1e-30 exactly 0.

### Would retraining help?

As a test, networks of the same sizes were trained with the new script `train_heart_attack.py` (He initialization, a validation set and early stopping, as for obesity). They are not in the repository. Averages over the 21 sizes, on the same test points:

| | Networks here | New script |
|---|--:|--:|
| Test accuracy | 78.3% | 79.2% |
| Test loss | 1.97 | 0.59 |

The accuracy is about the same, but the new networks are much less overconfident.

## Files

All networks are in `data/models/heart_attack`, each in three formats:

| Format | Created with |
|---|---|
| `.pth` | `Train_HeartAttack.py`, copied from the branch `dev` |
| `.nnet` | `data/scripts/models/pytorch2nnet.py`; input bounds 0 and 1, no further normalization |
| `.onnx` | `python_scripts/convert_pth_to_onnx.py`; opset 15, batch size 1 |

The outputs of the formats were compared on test points (all 61). They differ by at most 2e-04 (`.nnet`) and 2e-05 (`.onnx`), which is rounding. The predicted classes are the same on all of them. The `.nnet` files are also from `dev`, except for 50x12, which had none.

## Training new networks

The new script does not reproduce the networks above, and by default it overwrites them:

```sh
python data/scripts/models/train_heart_attack.py --save-dir <directory>
```
