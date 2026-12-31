# Dataset and training report: Adult

The UCI Adult dataset (predict whether a person earns more than $50K a year), prepared in December 2026 and 24 fully connected ReLU networks trained on it. The first part describes the dataset, the second one the [networks](#networks).

- **45,175 instances, 12 inputs, 2 classes.** Every feature is one column in [0,1]; nothing is one-hot encoded.
- **The classes are imbalanced:** 24.8% earn more than $50K, so always predicting `<=50K` gives 75.2% accuracy.
- **The benefit of a non-linear model is small:** a network with 16 hidden neurons is 0.6 points more accurate than logistic regression.
- **Rows with identical features are kept in the same split.** A plain stratified split would have put about 17% of the validation and test rows into the training data as well.

## Source

| | |
|---|---|
| Dataset | Adult, also known as Census Income; extracted from the 1994 US census |
| Original file | `data/datasets/adult/adult.csv`, 48,842 points, byte-identical to [the file of UCI](https://archive.ics.uci.edu/static/public/2/data.csv) that `ucimlrepo` (id 2) reads |
| Official parts | `adult.data` (32,561 points), then `adult.test` (16,281 points) |
| Target | `income`: 1 if `>50K`, 0 if `<=50K` |

Citations:

- R. Kohavi. *Scaling Up the Accuracy of Naive-Bayes Classifiers: a Decision-Tree Hybrid.* Proceedings of the Second International Conference on Knowledge Discovery and Data Mining (KDD), 1996.
- B. Becker and R. Kohavi. *Adult.* UCI Machine Learning Repository, 1996. https://doi.org/10.24432/C5XW20

## Cleaning

| Step | Rows before | Removed | Rows after |
|---|--:|--:|--:|
| Drop rows with missing values | 48,842 | 3,620 | 45,222 |
| Normalize the labels (`>50K.` to `>50K`) | 45,222 | 0 | 45,222 |
| Drop exact duplicates (all 15 original columns) | 45,222 | 47 | 45,175 |
| Drop `fnlwgt`, a sampling weight and not a personal attribute | 45,175 | 0 | 45,175 |
| Drop `education`, which encodes the same as `education-num` (checked: one-to-one) | 45,175 | 0 | 45,175 |
| Group `native-country` (41 values) into United-States (91.3%) and Other | 45,175 | 0 | 45,175 |

Missing values occur in `workclass` (2,799), `occupation` (2,809) and `native-country` (857).

**Repeated rows remain.** Without `fnlwgt` and `education`, 5,981 rows repeat an earlier one. They were different rows in the original data, so they were kept. There are 38,171 distinct inputs.

## Split

| Split | Instances | `<=50K` (0) | `>50K` (1) | Share of 1 |
|---|--:|--:|--:|--:|
| Training | 31,623 | 23,781 | 7,842 | 24.80% |
| Validation | 6,776 | 5,096 | 1,680 | 24.79% |
| Test | 6,776 | 5,096 | 1,680 | 24.79% |

The split is 70/15/15, stratified on the target, with seed 42. Rows with the same 12 features after clipping always go to the same split, even if their labels differ. This is not the official train/test split, so results are not directly comparable with papers that use that one.

The classes are not rebalanced. Class weights from the training data, n / (2 · n_class):

| | |
|---|---|
| Class 0 | 0.6649 |
| Class 1 | 2.0163 |
| `pos_weight` for `BCEWithLogitsLoss` | 3.0325 |

## Features

The **input dimension is 12**, in this order. All parameters come from the training data only.

| # | Feature | Type | Encoding before scaling to [0,1] | Scaled from |
|--:|---|---|---|---|
| 1 | `age` | numerical | clipped to the 1st and 99th percentile | 17–73 |
| 2 | `workclass` | nominal, 7 values | ordered index | |
| 3 | `education-num` | ordinal | none | 1–16 |
| 4 | `marital-status` | nominal, 7 values | ordered index | |
| 5 | `occupation` | nominal, 14 values | ordered index | |
| 6 | `relationship` | nominal, 6 values | ordered index | |
| 7 | `race` | nominal, 5 values | ordered index | |
| 8 | `sex` | binary | Female 0, Male 1 | |
| 9 | `capital-gain` | numerical | log1p | 0–99,999 |
| 10 | `capital-loss` | numerical | log1p | 0–4,356 |
| 11 | `hours-per-week` | numerical | clipped to the 1st and 99th percentile | 10–80 |
| 12 | `native-country` | binary | Other 0, United-States 1 | |

Percentiles are rounded to the nearest observed value, so the bounds are whole years and hours. Validation and test values outside the training range are clipped to [0,1].

### Order of the categories

Categories are ordered by their share of `>50K` in the training data, from lowest to highest. The value is the index divided by (number of categories - 1).

| Feature | Value | Category | Share of `>50K` | Training rows |
|---|--:|---|--:|--:|
| `workclass` | 0 | Without-pay | 14.3% | 14 |
| | 1/6 | Private | 21.9% | 23,199 |
| | 2/6 | State-gov | 26.8% | 1,371 |
| | 3/6 | Self-emp-not-inc | 27.0% | 2,687 |
| | 4/6 | Local-gov | 29.2% | 2,151 |
| | 5/6 | Federal-gov | 38.6% | 1,007 |
| | 1 | Self-emp-inc | 55.0% | 1,194 |
| `marital-status` | 0 | Never-married | 4.7% | 10,104 |
| | 1/6 | Separated | 7.3% | 993 |
| | 2/6 | Widowed | 8.9% | 901 |
| | 3/6 | Divorced | 10.1% | 4,442 |
| | 4/6 | Married-spouse-absent | 10.6% | 379 |
| | 5/6 | Married-AF-spouse | 41.7% | 24 |
| | 1 | Married-civ-spouse | 45.5% | 14,780 |
| `occupation` | 0 | Priv-house-serv | 1.2% | 168 |
| | 1/13 | Other-service | 3.9% | 3,400 |
| | 2/13 | Handlers-cleaners | 6.6% | 1,435 |
| | 3/13 | Farming-fishing | 11.2% | 1,014 |
| | 4/13 | Machine-op-inspct | 12.2% | 2,071 |
| | 5/13 | Adm-clerical | 13.1% | 3,813 |
| | 6/13 | Transport-moving | 20.6% | 1,658 |
| | 7/13 | Craft-repair | 22.8% | 4,154 |
| | 8/13 | Sales | 27.0% | 3,854 |
| | 9/13 | Tech-support | 28.9% | 984 |
| | 10/13 | Armed-Forces | 30.8% | 13 |
| | 11/13 | Protective-serv | 31.7% | 669 |
| | 12/13 | Prof-specialty | 45.2% | 4,156 |
| | 1 | Exec-managerial | 48.1% | 4,234 |
| `relationship` | 0 | Own-child | 1.6% | 4,565 |
| | 1/5 | Other-relative | 3.7% | 952 |
| | 2/5 | Unmarried | 6.1% | 3,396 |
| | 3/5 | Not-in-family | 10.3% | 8,128 |
| | 4/5 | Husband | 45.7% | 13,093 |
| | 1 | Wife | 48.0% | 1,489 |
| `race` | 0 | Black | 12.1% | 2,974 |
| | 1/4 | Amer-Indian-Eskimo | 12.4% | 323 |
| | 2/4 | Other | 14.3% | 245 |
| | 3/4 | White | 26.3% | 27,201 |
| | 1 | Asian-Pac-Islander | 27.3% | 880 |

### Skewness

On the training data, before any transformation and after all of them:

| Feature | Before | After | Zeros | Rows clipped |
|---|--:|--:|--:|--:|
| `age` | 0.53 | 0.44 | 0% | 264 |
| `capital-gain` | 11.68 | 3.05 | 91.5% | 0 |
| `capital-loss` | 4.60 | 4.33 | 95.4% | 0 |
| `hours-per-week` | 0.35 | 0.12 | 0% | 496 |

`log1p` hardly changes the skewness of `capital-loss`, which comes from the many zeros rather than from a long tail.

## Strongly related features

Computed on all 45,175 cleaned rows, in original units.

| Pair | Measure | Value |
|---|---|--:|
| `relationship` / `sex` | Cramér's V | 0.65 |
| `occupation` / `education-num` | correlation ratio | 0.57 |
| `marital-status` / `age` | correlation ratio | 0.56 |
| `marital-status` / `relationship` | Cramér's V | 0.49 |
| `marital-status` / `sex` | Cramér's V | 0.46 |
| `relationship` / `age` | correlation ratio | 0.46 |
| `occupation` / `sex` | Cramér's V | 0.44 |
| `race` / `native-country` | Cramér's V | 0.40 |
| `relationship` / `hours-per-week` | correlation ratio | 0.32 |

- These are all pairs of 0.3 or more. The correlation ratio, for a categorical and a numerical feature, was added to the requested measures.
- The numerical features and `education-num` are almost uncorrelated: the largest Pearson correlation is 0.15 (`education-num` / `hours-per-week`).
- **`relationship` nearly determines `sex` and `marital-status` for spouses.** Of 18,653 husbands all but one are male, of 2,091 wives all but one are female, and all of them are married (`Married-civ-spouse` or `Married-AF-spouse`). An explanation can therefore leave out `sex` although `relationship` reveals it.

## Baselines

Trained on the training split without class weights unless stated, evaluated on the validation split. The test split was not used. The MLP has one hidden layer of 16 ReLU neurons; its row gives the mean and standard deviation over 5 seeds (42–46).

| Model | Accuracy | Balanced acc. | F1 | ROC AUC |
|---|--:|--:|--:|--:|
| Always `<=50K` | 75.2% | 50.0% | 0.000 | 0.500 |
| Logistic regression | 83.7% | 74.7% | 0.633 | 0.893 |
| MLP, 16 neurons | 84.3 ± 0.3% | 75.9 ± 0.6% | 0.652 ± 0.008 | 0.902 ± 0.004 |
| Logistic regression, class weights | 79.9% | 80.5% | 0.668 | 0.893 |

**There is no clear gap between the two.** The MLP is better with all 5 seeds and on all four measures, but only by 0.6 points of accuracy and 1.2 of balanced accuracy. These baselines are therefore weak evidence for a non-trivial decision boundary. Class weights change the balanced accuracy far more (+5.8 points) than the hidden layer does.

## Things to be aware of

- **Missing values are marked in two ways** in the file of UCI: `?` in some rows and `NaN` in others. Removing only the rows with `?` would leave 1,221 incomplete rows.
- **The same input can have both labels.** This is the case for 1,023 inputs (3,827 rows), so no model can reach 100% accuracy, not even on the training data.
- **`capital-gain` = 99,999 looks like a cap, not a real amount.** It occurs in 229 rows, all with `>50K`. The next lower value is 41,310, so the feature can decide the class on its own.
- **Large parts of [0,1] contain no data.** After `log1p`, nonzero values of `capital-gain` start at 0.41 and those of `capital-loss` at 0.60. Categorical features only take the values listed above. A verifier that treats inputs as continuous also considers points in between, which do not correspond to any person.
- **The order of the categories comes from the labels.** It helps training, but distances have no meaning of their own: an interval of `occupation` groups jobs with similar income, not similar jobs. This also holds for the sensitive attribute `race`.
- **Some categories are very rare** in the training data: Armed-Forces (13 rows), Without-pay (14) and Married-AF-spouse (24). Their position in the order is unreliable. `Never-worked` disappears completely, as all its rows have a missing occupation.

## Files

All in `data/datasets/adult`:

| File | Content |
|---|---|
| `adult.csv` | the original dataset, unchanged |
| `adult_train_scaled.csv`, `adult_val_scaled.csv`, `adult_test_scaled.csv` | 12 features in [0,1], then `income` (0 or 1) |
| `metadata.json` | feature order and types, bounds, category values, class weights, seed, and how to map values back |
| `preprocess.py` | creates and checks all files above |

The script checks that all features are in [0,1] without missing values, that the columns are the same in all files, that no input occurs in two splits, and that decoding with `metadata.json` gives the cleaned data (up to clipping). All checks pass. A second run in an empty directory, with a new download, gave identical files.

## Reproducing

From the root of the repository, with numpy, pandas, scipy and scikit-learn installed (used: 2.0.2, 2.2.3, 1.13.1 and 1.6.1, on Python 3.9):

```sh
python data/datasets/adult/preprocess.py
```

It takes about 15 seconds and prints the numbers of this report. `adult.csv` is only downloaded if it does not exist, and is never overwritten.

## Sample files

`adult_s100_scaled.csv` has 100 random points of the test data (seed 42), with 30 of class 1. The smaller files are random subsets of it, made as for the other datasets:

| File | Points | Content |
|---|--:|---|
| `adult_s100_scaled.csv` | 100 | random test points with distinct inputs |
| `adult_s100_scaled_long.csv` | 20 | the points of `_short`, then 12 others |
| `adult_s100_scaled_short.csv` | 8 | |
| `adult_s100_scaled_smoke.csv` | 1 | |

- None of the 100 inputs occurs in the training or validation data.
- `data/datasets/mode_sample_maps.csv` maps the points of the smaller files to those of `adult_s100_scaled.csv` (both counted from 1).
- `data/scripts/models/sample_adult.py` creates the first file, `make_mode_datasets.py` of the branch `cav27` the others, with `adult` appended to its `BENCHMARKS`.

# Networks

24 fully connected ReLU networks with a single output, trained in December 2026 on the scaled dataset above. The procedure is that of obesity, except for the batch size, the weight decay and the maximum number of epochs.

- All 24 networks converge, with a test accuracy of 84.0–84.8% (always predicting `<=50K` gives 75.2%, logistic regression 83.4%).
- There is little overfitting: training accuracy is 0.9–1.8 points above test accuracy.
- Accuracy does not improve with depth or width: `adult_50x1`, with 701 parameters, does as well as networks with 500,000.

## Configuration

| | |
|---|---|
| Architecture | `FCNetBinary`: 12 inputs, N hidden layers of 50 or 200 ReLU neurons, 1 output (`>50K` if positive), as for heart_attack |
| Hidden layers | 1–10, 12, 14 |
| Data | the training, validation and test files above |
| Loss | binary cross-entropy, without class weights |
| Optimizer | Adam, learning rate 1e-3, no weight decay |
| Batch size | 128 |
| Epochs | at most 1000; stops after 30 epochs without a lower validation loss |
| Saved weights | those of the epoch with the lowest validation loss |
| Initialization | He uniform, zero biases |
| Seed | 42 |

The test data was not used for training, for choosing the settings or for choosing the epoch.

### Differences from obesity

The settings were compared on the validation data, each with one seed. Tiny weights are those below 1e-6.

| Setting | 50x3: val. loss | Tiny | 200x3: val. loss | Tiny | 200x14: val. loss | Tiny |
|---|--:|--:|--:|--:|--:|--:|
| As for obesity: batch size 16, weight decay 1e-4 | 0.320 | 48% | 0.321 | 83% | not finished | |
| Batch size 16, no weight decay | 0.326 | 0% | 0.325 | 0% | not finished | |
| Batch size 128, weight decay 1e-4 | 0.320 | 23% | 0.321 | 53% | 0.324 | 68% |
| **Batch size 128, no weight decay** | 0.326 | 0% | 0.323 | 0% | 0.333 | 0% |

- **No weight decay**, as for the image networks. With it, 23–83% of the weights are shrunk to almost 0, so the networks are in effect much smaller than their names say, which would distort comparisons between sizes. The cost is a slightly higher validation loss (by 0.003–0.009); the accuracy is at most 0.6 points lower.
- **Batch size 128**, as for MNIST. There are 21 times more training points than for obesity. Size 16 takes 3–6 times longer without a better result. Its two runs with 200x14 were stopped, as they could not change the choice.
- **At most 1000 epochs** instead of 300. This only matters for `adult_50x1`, which was still improving after 300 epochs and stopped after 490. All others stopped after at most 227.

A learning rate of 3e-4 and a cosine schedule over 30 epochs (both with weight decay) were also tried and gave no clear improvement.

### Class weights

The networks are trained without class weights, as for obesity, so they favour the common class. With `pos_weight` 3.03 (and weight decay 1e-4), on the validation data:

| Network | Accuracy without / with | Balanced acc. without / with | F1 without / with |
|---|--:|--:|--:|
| 50x3 | 84.7 / 80.5 | 76.7 / 82.3 | 0.66 / 0.69 |
| 200x3 | 84.8 / 79.9 | 77.0 / 82.0 | 0.67 / 0.68 |
| 200x14 | 84.7 / 78.2 | 76.8 / 81.6 | 0.66 / 0.67 |

Class weights mostly move the decision threshold: they gain about 5 points of balanced accuracy, lose 4–7 points of accuracy and barely change F1.

## Results

`adult_WxN` has N hidden layers of W neurons. Accuracies are in %, the gap (training minus test accuracy) in percentage points. Balanced accuracy and F1 are on the test data.

| Network | Parameters | Best epoch | Train acc. | Val. acc. | Test acc. | Gap | Test bal. acc. | Test F1 | Train loss | Val. loss | Test loss |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `adult_50x1` | 701 | 460 | 85.9 | 84.6 | 84.7 | 1.2 | 77.0 | 0.67 | 0.301 | 0.319 | 0.326 |
| `adult_50x2` | 3,251 | 80 | 85.8 | 84.8 | 84.4 | 1.4 | 77.5 | 0.67 | 0.302 | 0.322 | 0.329 |
| `adult_50x3` | 5,801 | 54 | 85.9 | 84.3 | 84.7 | 1.2 | 76.7 | 0.66 | 0.300 | 0.326 | 0.331 |
| `adult_50x4` | 8,351 | 21 | 85.8 | 84.9 | 84.6 | 1.1 | 76.5 | 0.66 | 0.301 | 0.322 | 0.332 |
| `adult_50x5` | 10,901 | 22 | 85.8 | 84.5 | 84.5 | 1.3 | 77.5 | 0.67 | 0.305 | 0.328 | 0.332 |
| `adult_50x6` | 13,451 | 17 | 85.7 | 84.6 | 84.1 | 1.6 | 75.7 | 0.65 | 0.306 | 0.325 | 0.333 |
| `adult_50x7` | 16,001 | 15 | 85.5 | 84.6 | 84.2 | 1.4 | 75.8 | 0.65 | 0.307 | 0.329 | 0.339 |
| `adult_50x8` | 18,551 | 24 | 85.6 | 84.4 | 84.0 | 1.6 | 77.1 | 0.66 | 0.305 | 0.328 | 0.348 |
| `adult_50x9` | 21,101 | 17 | 85.3 | 84.4 | 84.1 | 1.2 | 75.8 | 0.65 | 0.309 | 0.331 | 0.339 |
| `adult_50x10` | 23,651 | 19 | 85.5 | 84.5 | 84.3 | 1.2 | 74.1 | 0.63 | 0.306 | 0.332 | 0.337 |
| `adult_50x12` | 28,751 | 19 | 85.6 | 84.5 | 84.4 | 1.2 | 74.2 | 0.63 | 0.303 | 0.327 | 0.336 |
| `adult_50x14` | 33,851 | 20 | 85.9 | 84.3 | 84.4 | 1.5 | 75.5 | 0.65 | 0.302 | 0.330 | 0.337 |
| `adult_200x1` | 2,801 | 197 | 86.1 | 84.5 | 84.4 | 1.7 | 75.7 | 0.65 | 0.296 | 0.323 | 0.330 |
| `adult_200x2` | 43,001 | 31 | 86.0 | 84.7 | 84.5 | 1.5 | 75.8 | 0.65 | 0.297 | 0.321 | 0.329 |
| `adult_200x3` | 83,201 | 21 | 86.0 | 84.5 | 84.8 | 1.2 | 76.5 | 0.66 | 0.296 | 0.323 | 0.329 |
| `adult_200x4` | 123,401 | 14 | 86.0 | 84.6 | 84.4 | 1.5 | 76.3 | 0.66 | 0.300 | 0.327 | 0.334 |
| `adult_200x5` | 163,601 | 17 | 86.0 | 84.5 | 84.5 | 1.6 | 75.4 | 0.65 | 0.296 | 0.329 | 0.333 |
| `adult_200x6` | 203,801 | 20 | 86.3 | 84.6 | 84.4 | 1.8 | 76.8 | 0.66 | 0.291 | 0.330 | 0.334 |
| `adult_200x7` | 244,001 | 15 | 85.6 | 84.6 | 84.0 | 1.7 | 76.4 | 0.66 | 0.302 | 0.331 | 0.339 |
| `adult_200x8` | 284,201 | 12 | 85.7 | 84.2 | 84.5 | 1.2 | 77.0 | 0.67 | 0.303 | 0.329 | 0.333 |
| `adult_200x9` | 324,401 | 11 | 85.7 | 84.5 | 84.2 | 1.4 | 75.9 | 0.65 | 0.306 | 0.327 | 0.336 |
| `adult_200x10` | 364,601 | 14 | 85.5 | 84.2 | 84.1 | 1.4 | 73.3 | 0.62 | 0.306 | 0.330 | 0.335 |
| `adult_200x12` | 445,001 | 10 | 85.5 | 84.7 | 84.3 | 1.2 | 74.6 | 0.64 | 0.305 | 0.326 | 0.337 |
| `adult_200x14` | 525,401 | 6 | 85.2 | 84.1 | 84.3 | 0.9 | 76.6 | 0.66 | 0.316 | 0.333 | 0.341 |
| *Logistic regression* | 13 | | 84.1 | 83.7 | 83.4 | 0.7 | 73.8 | 0.62 | 0.341 | 0.344 | 0.353 |

- **Small differences are mostly noise.** There is one seed per network, and the standard error of a test accuracy is about 0.4 points. The networks are all within 0.8 points.
- **The gain over logistic regression is small** (0.6–1.4 points), as for the baselines above. The networks are meaningful classifiers, but the task needs little non-linearity.
- **The deepest networks learn reliably.** Networks with 10, 12 and 14 layers were also trained with seeds 43 and 44: none collapsed, with test accuracies of 83.8–84.6%.
- **The networks miss many people with `>50K`.** The balanced accuracy is 73–78%, because of the imbalance (see above). It varies more between networks than the accuracy does, so compare networks on both.
- **Deeper networks start to overfit sooner:** the best epoch falls from 460 (50x1) to 6 (200x14). Early stopping is what keeps the gap small.
- **No tiny weights:** in every network, less than 0.005% of the weights are below 1e-6.

## Files of the networks

All networks are in `data/models/adult`, each in three formats:

| Format | Created with |
|---|---|
| `.pth` | `data/scripts/models/train_adult.py` |
| `.nnet` | `data/scripts/models/pytorch2nnet.py`; input bounds 0 and 1, no further normalization |
| `.onnx` | `python_scripts/convert_pth_to_onnx.py`; opset 15, batch size 1 |

The formats were compared on all 45,175 points. The outputs differ by at most 4e-05 (`.onnx`) and 2e-04 (`.nnet`), which is rounding. The predicted classes of `.pth` and `.nnet` are the same with one exception: for 50x10, they disagree on row 25916 of the training file (counting from 0), where the output is 0 up to 1e-6. Avoid this point as a sample for 50x10.

## Neuron activations

`data/neuron_activations/adult` contains, for each network and each sample file, the neurons whose activation is the same in the sample and in a counterexample. They were computed as for the other datasets: PGD with a perturbation of at most 0.3 per feature.

- 2318 of the 2400 pairs of a network and a sample of `adult_s100_scaled.csv` have activations. For the other 82, no counterexample was found, so they are left out of the files. Two samples account for 44 of them: 57, which has none in any network, and 22, which has one in only 4 networks.
- On average, 74% of the neurons of a network do not change.

```sh
PYTHONPATH=. python python_scripts/adversarial/activation_diff.py adult
```

## Reproducing the networks

From the root of the repository:

```sh
# All networks, or only selected ones
python data/scripts/models/train_adult.py
python data/scripts/models/train_adult.py --hidden-sizes 50 --num-layers 12 14

# .nnet of all networks
PYTHONPATH=. python data/scripts/models/pytorch2nnet.py adult

# .onnx of all networks, compared with the .pth on the test data
python python_scripts/convert_pth_to_onnx.py data/models/adult --overwrite --verify --dataset data/datasets/adult/adult_test_scaled.csv --samples 0
```

Training `adult_200x3` and `adult_200x14` a second time gave identical weights (PyTorch 2.8.0, CPU, one thread).
