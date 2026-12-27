"""Train fully connected networks on the obesity dataset (see normalize_obesity.py)."""
import torch

from train_common import Config, load_csv, main, split_randomly


def load_data(_):
    df, y = load_csv("./data/datasets/obesity/obesity_all.csv")  # already in [0,1]
    x = torch.FloatTensor(df.values.copy())
    n = len(y)
    n_train, n_val = int(0.7 * n), int(0.1 * n)
    return split_randomly(x, y, [n_train, n_val, n - n_train - n_val])


if __name__ == '__main__':
    main(Config(
        name="obesity", save_dir="./data/models/obesity", num_outputs=7,
        batch_size=16, epochs=300, patience=30, learning_rate=1e-3, weight_decay=1e-4,
    ), load_data)
