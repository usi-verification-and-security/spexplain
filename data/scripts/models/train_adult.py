"""Train fully connected networks with a single output on the Adult dataset (see data/datasets/adult/preprocess.py)."""
import torch

from train_common import Config, load_csv, main


def load_data(_):
    splits = []
    for split in ("train", "val", "test"):
        df, y = load_csv(f"./data/datasets/adult/adult_{split}_scaled.csv")  # already in [0,1]
        splits.append((torch.FloatTensor(df.values.copy()), y))
    return splits


if __name__ == '__main__':
    main(Config(
        name="adult", save_dir="./data/models/adult", num_outputs=1,
        # Unlike for obesity, a weight decay of 1e-4 would shrink 23-83% of the weights to almost 0
        batch_size=128, epochs=1000, patience=30, learning_rate=1e-3, weight_decay=0.0,
    ), load_data)
