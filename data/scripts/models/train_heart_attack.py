"""Train fully connected networks with a single output on the heart attack dataset."""
import torch

from train_common import Config, load_csv, main, split_randomly


def load_data(_):
    df, y = load_csv("./data/datasets/heart_attack/heart_attack_full.csv")  # not scaled
    df = (df - df.min()) / (df.max() - df.min())  # as in heart_attack_*_scaled.csv
    x = torch.FloatTensor(df.values.copy())
    n = len(y)
    n_train, n_val = int(0.7 * n), int(0.1 * n)
    return split_randomly(x, y, [n_train, n_val, n - n_train - n_val])


if __name__ == '__main__':
    main(Config(
        name="heart_attack", save_dir="./data/models/heart_attack", num_outputs=1,
        batch_size=16, epochs=300, patience=30, learning_rate=1e-3, weight_decay=1e-4,
    ), load_data)
