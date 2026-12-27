"""Train fully connected networks on GTSRB, with the images resized to 32x32.

The training data is not augmented: random rotations, shifts, zooms and changes of brightness
lowered the validation accuracy of these networks by 14-28 points."""
import os
from collections import defaultdict

import numpy as np
import torch
import torchvision

from train_common import Config, main


def to_tensors(dataset):
    resize = torchvision.transforms.Resize((32, 32))
    images, labels = zip(*((np.array(resize(image)), label) for image, label in dataset))
    return torch.tensor(np.stack(images)).permute(0, 3, 1, 2).contiguous(), torch.tensor(labels)


def load_images(data_root):
    """Reading the ~39000 image files is slow, so the resized images are stored in a single file"""
    cache_path = os.path.join(data_root, "gtsrb", "resized_32x32.pt")
    if os.path.exists(cache_path):
        return torch.load(cache_path)

    train = torchvision.datasets.GTSRB(data_root, split="train", download=True)
    test = torchvision.datasets.GTSRB(data_root, split="test", download=True)
    data = {
        "train": to_tensors(train),
        "train_tracks": [os.path.basename(path).split("_")[0] for path, _ in train._samples],
        "test": to_tensors(test),
    }
    torch.save(data, cache_path)
    return data


def load_data(data_root):
    data = load_images(data_root)
    x, y = data["train"]

    # The training data consists of tracks: 30 almost identical images of the same sign (<track>_<image>.ppm).
    # Use whole tracks for validation, otherwise the validation data is nearly the same as the training data.
    tracks = defaultdict(lambda: defaultdict(list))
    for i, (label, track) in enumerate(zip(y.tolist(), data["train_tracks"])):
        tracks[label][track].append(i)
    generator = torch.Generator().manual_seed(42)
    train_idx, val_idx = [], []
    for label in sorted(tracks):
        names = sorted(tracks[label])
        n_val = max(1, round(0.1 * len(names)))
        for k, t in enumerate(torch.randperm(len(names), generator=generator).tolist()):
            (val_idx if k < n_val else train_idx).extend(tracks[label][names[t]])

    return [(x[train_idx], y[train_idx]), (x[val_idx], y[val_idx]), data["test"]]


if __name__ == '__main__':
    main(Config(
        name="gtsrb", save_dir="./data/models/gtsrb", num_outputs=43, data_root="./data/datasets",
        batch_size=128, epochs=60, cosine=True, learning_rate=3e-4, weight_decay=0,
        num_layers=(*range(1, 11), 12, 14, 18, 24, 30),
    ), load_data)
