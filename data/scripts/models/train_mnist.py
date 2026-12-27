"""Train fully connected networks on MNIST."""
import torchvision

from train_common import Config, main, split_randomly


def load_data(data_root):
    train = torchvision.datasets.MNIST(data_root, train=True, download=True)
    test = torchvision.datasets.MNIST(data_root, train=False, download=True)
    return [*split_randomly(train.data, train.targets, [55000, 5000]), (test.data, test.targets)]


if __name__ == '__main__':
    main(Config(
        name="mnist", save_dir="./data/models/mnist", num_outputs=10, data_root="./data/datasets/mnist",
        batch_size=128, epochs=30, cosine=True, learning_rate=1e-3, weight_decay=0,
        num_layers=(*range(1, 11), 12, 14, 18, 24, 30),
    ), load_data)
