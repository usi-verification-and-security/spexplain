#!/usr/bin/env python3
"""Download and preprocess the UCI Adult dataset.

Writes adult.csv (the original, never overwritten), adult_{train,val,test}_scaled.csv
and metadata.json next to this script, then checks the files and prints the numbers
documented in data/models/training_reports/adult.md.

Requires numpy, pandas, scipy and scikit-learn. Run: python data/datasets/adult/preprocess.py
"""

import hashlib
import itertools
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats.contingency import association
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier

SEED = 42
OUT = Path(__file__).resolve().parent

# The file that ucimlrepo.fetch_ucirepo(id=2) reads: adult.data followed by adult.test.
URL = "https://archive.ics.uci.edu/static/public/2/data.csv"
SHA256 = "26b38f8623766396e2ba0d1a235a283db8ed993cc32bf32fc8aab09708c3bdf2"

TARGET = "income"
FEATURES = ["age", "workclass", "education-num", "marital-status", "occupation", "relationship",
            "race", "sex", "capital-gain", "capital-loss", "hours-per-week", "native-country"]
CLIPPED = ["age", "hours-per-week"]
LOGGED = ["capital-gain", "capital-loss"]
NUMERICAL = ["age", "capital-gain", "capital-loss", "hours-per-week"]
MINMAX = NUMERICAL + ["education-num"]
NOMINAL = ["workclass", "marital-status", "occupation", "relationship", "race"]
BINARY = {"sex": {"Female": 0.0, "Male": 1.0},
          "native-country": {"Other": 0.0, "United-States": 1.0}}
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}


def section(title):
    print(f"\n== {title}")


# --- Data ---------------------------------------------------------------------------------

def load_original():
    path = OUT / "adult.csv"
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=120) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise RuntimeError(f"{URL} is not the expected version of the dataset")
        with open(path, "xb") as f:  # "x": fails rather than overwrites
            f.write(content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise RuntimeError(f"{path} was modified; it should be the original dataset")
    # Missing values are "?" in some rows and "NaN" in others; pandas always recognises the latter.
    return pd.read_csv(path, na_values="?")


def clean(raw):
    section("Cleaning")
    print(f"original: {len(raw)} rows; missing per column: "
          f"{raw.isna().sum()[lambda s: s > 0].to_dict()}")
    df = raw.dropna()
    print(f"rows with missing values: {len(raw) - len(df)} removed, {len(df)} left")

    # Before looking for duplicates, as "<=50K" and "<=50K." are the same label.
    df = df.assign(**{TARGET: df[TARGET].str.rstrip(".").map({"<=50K": 0, ">50K": 1})})
    assert df[TARGET].notna().all()
    n = len(df)
    df = df.drop_duplicates()
    print(f"exact duplicates: {n - len(df)} removed, {len(df)} left")

    assert (df.groupby("education")["education-num"].nunique() == 1).all()
    assert df["education"].nunique() == df["education-num"].nunique()
    us = df["native-country"] == "United-States"
    print(f"native-country: {df['native-country'].nunique()} values, "
          f"{us.mean():.1%} United-States")
    df = df.assign(**{"native-country": np.where(us, "United-States", "Other")})
    df = df[FEATURES + [TARGET]].reset_index(drop=True)  # drops fnlwgt and education

    labels = df.groupby(FEATURES)[TARGET].agg(["size", "nunique"])
    conflicting = labels[labels["nunique"] > 1]
    print(f"after dropping fnlwgt and education: {df.duplicated().sum()} rows repeat an earlier "
          f"one (kept); {len(labels)} distinct inputs, of which {len(conflicting)} have both "
          f"labels ({conflicting['size'].sum()} rows)")
    return df


# --- Split --------------------------------------------------------------------------------

def clip_bounds(train):
    # "nearest": the bounds are values that occur in the data, so whole years and hours
    return {c: tuple(float(q) for q in train[c].quantile([0.01, 0.99], interpolation="nearest"))
            for c in CLIPPED}


def apply_clip(df, bounds):
    return df.assign(**{c: df[c].clip(*bounds[c]) for c in bounds})


def grouped_split(df, bounds):
    """Stratified split that keeps rows with the same (clipped) features together.

    Repeated inputs are assigned at random, each as a whole. Inputs that occur once then
    fill up each class, so the class sizes of the splits are exact.
    """
    rng = np.random.default_rng(SEED)
    names = list(SPLITS)
    group = apply_clip(df, bounds).groupby(FEATURES, sort=True).ngroup().to_numpy()
    size = np.bincount(group)
    of_group = rng.choice(len(names), size=len(size), p=list(SPLITS.values()))
    split = of_group[group]
    single = size[group] == 1
    for label in (0, 1):
        in_class = (df[TARGET] == label).to_numpy()
        n = in_class.sum()
        want = np.array([0, round(SPLITS["val"] * n), round(SPLITS["test"] * n)])
        want[0] = n - want.sum()
        missing = want - np.bincount(split[in_class & ~single], minlength=len(names))
        assert (missing >= 0).all()
        split[rng.permutation(np.flatnonzero(in_class & single))] = np.repeat(
            np.arange(len(names)), missing)
    return {name: df[split == i] for i, name in enumerate(names)}


def make_splits(df):
    # Clipping can make rows identical, but its bounds come from the training set. So repeat
    # the split until the bounds used for grouping are those of the resulting training set.
    bounds = {}
    for _ in range(20):
        splits = grouped_split(df, bounds)
        new = clip_bounds(splits["train"])
        if new == bounds:
            return splits, bounds
        bounds = new
    raise RuntimeError("the clipping bounds do not converge")


# --- Transformations ----------------------------------------------------------------------

def fit(train, bounds):
    """All parameters of the transformations, from the training set only."""
    params = {}
    clipped = apply_clip(train, bounds)
    for c in FEATURES:
        if c in MINMAX:
            x = np.log1p(clipped[c]) if c in LOGGED else clipped[c]
            params[c] = {"type": "ordinal" if c == "education-num" else "numerical",
                         "clip": list(bounds[c]) if c in bounds else None,
                         "log1p": c in LOGGED,
                         "scale_min": float(x.min()), "scale_max": float(x.max())}
        elif c in BINARY:
            params[c] = {"type": "binary", "mapping": BINARY[c]}
        else:
            stats = train.groupby(c)[TARGET].agg(["mean", "size"]).reset_index()
            stats = stats.sort_values(["mean", c])
            params[c] = {
                "type": "nominal",
                "mapping": {k: i / (len(stats) - 1) for i, k in enumerate(stats[c])},
                "train_positive_rate": dict(zip(stats[c], stats["mean"].astype(float))),
                "train_count": dict(zip(stats[c], stats["size"].astype(int).tolist()))}
    return params


def transform(df, params):
    out = {}
    for c in FEATURES:
        p = params[c]
        if "mapping" in p:
            out[c] = df[c].map(p["mapping"]).astype(float)  # unseen categories become NaN
            assert out[c].notna().all(), f"{c}: category that is not in the training set"
        else:
            x = df[c].clip(*p["clip"]) if p["clip"] else df[c]
            x = np.log1p(x) if p["log1p"] else x
            out[c] = ((x - p["scale_min"]) / (p["scale_max"] - p["scale_min"])).clip(0, 1)
    return pd.DataFrame(out).assign(**{TARGET: df[TARGET]})


def inverse(scaled, params):
    """Back to original units, as described in metadata.json."""
    out = {}
    for c in FEATURES:
        p = params[c]
        if "mapping" in p:
            values = np.array(list(p["mapping"].values()))
            nearest = np.abs(scaled[c].to_numpy()[:, None] - values).argmin(axis=1)
            out[c] = np.array(list(p["mapping"]))[nearest]
        else:
            x = scaled[c] * (p["scale_max"] - p["scale_min"]) + p["scale_min"]
            out[c] = np.expm1(x) if p["log1p"] else x
    return pd.DataFrame(out)


# --- Checks -------------------------------------------------------------------------------

def check_files(files, splits, params):
    section("Check 1: files")
    for name, f in files.items():
        assert list(f.columns) == FEATURES + [TARGET]
        assert not f.isna().any().any()
        assert f[FEATURES].min().min() >= 0 and f[FEATURES].max().max() <= 1
        assert set(f[TARGET]) == {0, 1}
        # Decoding gives the cleaned data, up to clipping (and the training range).
        back, orig = inverse(f, params), splits[name].reset_index(drop=True)
        for c in FEATURES:
            if "mapping" in params[c]:
                assert (back[c] == orig[c]).all()
            else:
                lo, hi = (splits["train"][c].min(), splits["train"][c].max())
                lo, hi = params[c]["clip"] or (lo, hi)
                assert np.allclose(back[c], orig[c].clip(lo, hi), atol=1e-6)
        print(f"{name}: {len(f)} rows, {len(FEATURES)} features in [0, 1], no NaN, "
              f"{f.duplicated().sum()} repeated rows within the split")
    inputs = {n: set(map(tuple, f[FEATURES].to_numpy())) for n, f in files.items()}
    for a, b in itertools.combinations(inputs, 2):
        assert not inputs[a] & inputs[b], f"{a} and {b} share rows"
    print("no input occurs in more than one split, even with a different label")


def correlation_ratio(categories, values):
    means = values.groupby(categories).transform("mean")
    return float(np.sqrt(((means - values.mean()) ** 2).sum()
                         / ((values - values.mean()) ** 2).sum()))


def associations(df):
    section("Check 2: associations (all cleaned rows, original units)")
    categorical = [c for c in FEATURES if c not in MINMAX]
    pearson = df[MINMAX].corr()
    print("Pearson:\n" + pearson.round(3).to_string())
    print("Cramer's V:")
    v = sorted(((association(pd.crosstab(df[a], df[b]).to_numpy(), method="cramer"), a, b)
                for a, b in itertools.combinations(categorical, 2)), reverse=True)
    for value, a, b in v:
        print(f"  {value:.3f}  {a} / {b}")
    print("Correlation ratio (categorical / numerical), top 8:")
    eta = sorted(((correlation_ratio(df[a], df[b]), a, b)
                  for a in categorical for b in MINMAX), reverse=True)
    for value, a, b in eta[:8]:
        print(f"  {value:.3f}  {a} / {b}")
    print(pd.crosstab(df["relationship"], df["sex"]).to_string())
    print(pd.crosstab(df["relationship"], df["marital-status"]).to_string())


def baselines(files):
    section("Check 3: baselines (validation set)")
    x, y = files["train"][FEATURES].to_numpy(), files["train"][TARGET].to_numpy()
    xv, yv = files["val"][FEATURES].to_numpy(), files["val"][TARGET].to_numpy()
    seeds = range(SEED, SEED + 5)
    models = {"majority class": None,
              "logistic regression": LogisticRegression(max_iter=1000),
              "logistic regression, class weights": LogisticRegression(
                  max_iter=1000, class_weight="balanced")}
    for s in seeds:
        models[f"MLP 16 ReLU, seed {s}"] = MLPClassifier((16,), max_iter=300, random_state=s)

    def scores(model):
        if model is None:
            p = np.zeros(len(yv))
        else:
            p = model.fit(x, y).predict_proba(xv)[:, 1]
        pred = p > 0.5
        converged = model is None or model.n_iter_ < model.max_iter
        return [accuracy_score(yv, pred), balanced_accuracy_score(yv, pred),
                f1_score(yv, pred), roc_auc_score(yv, p), bool(np.all(converged))]

    result = Parallel(n_jobs=4)(delayed(scores)(m) for m in models.values())
    table = pd.DataFrame(result, index=list(models),
                         columns=["accuracy", "balanced acc.", "F1", "ROC AUC", "converged"])
    print(table.round(4).to_string())
    mlp = table[table.index.str.startswith("MLP")].drop(columns="converged").astype(float)
    print("MLP mean:", mlp.mean().round(4).to_dict())
    print("MLP std: ", mlp.std().round(4).to_dict())


# --- Main ---------------------------------------------------------------------------------

def main():
    df = clean(load_original())
    splits, bounds = make_splits(df)
    params = fit(splits["train"], bounds)
    scaled = {name: transform(s, params) for name, s in splits.items()}

    section("Splits")
    for name, s in splits.items():
        print(f"{name}: {len(s)} rows ({len(s) / len(df):.2%}), class 0: {(s[TARGET] == 0).sum()}, "
              f"class 1: {(s[TARGET] == 1).sum()} ({s[TARGET].mean():.2%})")
    counts = splits["train"][TARGET].value_counts()
    weights = {str(k): float(len(splits["train"]) / (2 * counts[k])) for k in (0, 1)}
    pos_weight = float(counts[0] / counts[1])
    print(f"class weights: {weights}, pos_weight: {pos_weight}")

    section("Encodings (training set)")
    for c, p in params.items():
        if p["type"] != "nominal":
            print(f"{c}: {p}")
            continue
        print(f"{c}:")
        for k, value in p["mapping"].items():
            print(f"  {value:.4f}  {k}: positive rate {p['train_positive_rate'][k]:.4f}, "
                  f"{p['train_count'][k]} rows")

    section("Numerical features (training set)")
    train = splits["train"]
    print(pd.DataFrame({
        "skewness before": train[NUMERICAL].skew(),
        "skewness after": scaled["train"][NUMERICAL].skew(),
        "zeros": (train[NUMERICAL] == 0).mean(),
        "rows changed by clipping": {
            c: int((train[c] != apply_clip(train, bounds)[c]).sum()) for c in NUMERICAL},
        "original max": train[NUMERICAL].max(),
        "rows at max": (train[NUMERICAL] == train[NUMERICAL].max()).sum(),
    }).round(3).to_string())
    for c in LOGGED:
        nonzero = scaled["train"][c][scaled["train"][c] > 0]
        print(f"{c}: scaled nonzero values are in [{nonzero.min():.3f}, {nonzero.max():.3f}]")
    top = df[df["capital-gain"] == df["capital-gain"].max()]
    print(f"capital-gain = {top['capital-gain'].iloc[0]}: {len(top)} rows in all splits, "
          f"{top[TARGET].mean():.1%} positive")

    for name, s in scaled.items():
        s.to_csv(OUT / f"adult_{name}_scaled.csv", index=False, lineterminator="\n")
    metadata = {
        "dataset": "UCI Adult", "source": URL, "doi": "10.24432/C5XW20", "sha256": SHA256,
        "seed": SEED,
        "feature_order": FEATURES, "input_dimension": len(FEATURES),
        "target": {"name": TARGET, "mapping": {"<=50K": 0, ">50K": 1}},
        "transformation": "numerical/ordinal: x -> clip (if set) -> log1p (if set) -> "
                          "(x - scale_min) / (scale_max - scale_min) -> clip to [0, 1]; "
                          "scale_min and scale_max are after log1p. categorical: mapping",
        "inverse": "x = scaled * (scale_max - scale_min) + scale_min, then expm1 if log1p",
        "features": params,
        "class_weights": weights, "pos_weight": pos_weight,
        "splits": {n: {"rows": len(s), "class_0": int((s[TARGET] == 0).sum()),
                       "class_1": int((s[TARGET] == 1).sum())} for n, s in splits.items()},
    }
    with open(OUT / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
        f.write("\n")

    files = {n: pd.read_csv(OUT / f"adult_{n}_scaled.csv") for n in SPLITS}
    with open(OUT / "metadata.json", encoding="utf-8") as f:
        check_files(files, splits, json.load(f)["features"])
    associations(df)
    baselines(files)


if __name__ == "__main__":
    main()
