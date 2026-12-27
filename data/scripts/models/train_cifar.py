"""Train fully connected networks on CIFAR-10."""
import torch
import torch.nn.functional as F
import torchvision

from train_common import Config, main, split_randomly


def augment(x):
    """Random shifts by up to 4 pixels and horizontal flips"""
    n, _, size, _ = x.shape
    pixels = torch.arange(size)
    rows = torch.randint(0, 9, (n, 1)) + pixels
    cols = torch.randint(0, 9, (n, 1)) + torch.where(torch.rand(n, 1) < 0.5, pixels.flip(0), pixels)
    padded = F.pad(x, (4, 4, 4, 4))
    return padded[torch.arange(n)[:, None, None], :, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2).contiguous()


def load_data(data_root):
    train = torchvision.datasets.CIFAR10(data_root, train=True, download=True)
    test = torchvision.datasets.CIFAR10(data_root, train=False, download=True)
    (x, y), (x_test, y_test) = ((torch.tensor(d.data).permute(0, 3, 1, 2).contiguous(), torch.tensor(d.targets))
                                for d in (train, test))
    return [*split_randomly(x, y, [45000, 5000]), (x_test, y_test)]


if __name__ == '__main__':
    main(Config(
        name="cifar", save_dir="./data/models/cifar10", num_outputs=10, data_root="./data/datasets/cifar10",
        batch_size=128, epochs=50, cosine=True, learning_rate=3e-4, weight_decay=0, augment=augment,
        num_layers=(*range(1, 11), 12, 14, 18, 24, 30),
    ), load_data)
