"""Sample adult_s100_scaled.csv: 100 random points of the Adult test data (see data/datasets/adult/preprocess.py).

Points with the same inputs as an already chosen one are skipped, so the 100 points are distinct.
The smaller datasets (_long, _short, _smoke) are made from this one by make_mode_datasets.py of the
branch cav27, with 'adult' appended to its BENCHMARKS.

Run it from the root of the repository.
"""
import pandas as pd

SEED = 42
DIR = "data/datasets/adult"

if __name__ == '__main__':
    # As text, so that the values stay exactly the same
    test = pd.read_csv(f"{DIR}/adult_test_scaled.csv", dtype=str)
    inputs = list(test.columns[:-1])
    samples = test.sample(frac=1, random_state=SEED).drop_duplicates(subset=inputs).head(100)
    samples.to_csv(f"{DIR}/adult_s100_scaled.csv", index=False, lineterminator="\n")
    print(f"{len(samples)} samples, {(samples.iloc[:, -1] == '1').sum()} of class 1")
