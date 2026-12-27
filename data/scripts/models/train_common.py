"""The training procedure shared by all train_<dataset>.py scripts.

- The inputs are in [0,1], as in the datasets (*_scaled.csv) and as the input bounds in the .nnet files.
  Do not standardize them (e.g. with transforms.Normalize): the networks would not match these files.
- The epoch with the lowest validation loss is saved. The test data is only used once, at the end,
  and it is never augmented.
- The layers use the He initialization. With the default one of nn.Linear, the signal vanishes
  in the deep networks, which then learn badly or not at all.
- The networks for images are trained without weight decay. With it, Adam shrinks the weights that do not
  affect the loss (e.g. those of pixels that are always black) to tiny values, down to 1e-43.
"""
import argparse
import copy
import os
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler, TensorDataset

from models import FCNet, FCNetBinary


@dataclass
class Config:
    name: str                 # the networks are saved as <name>_<hidden size>x<number of hidden layers>.pth
    save_dir: str
    num_outputs: int          # 1 for binary classification with a single output
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    patience: Optional[int] = None   # stop after this many epochs without a lower validation loss
    cosine: bool = False             # decrease the learning rate to 0 during the training
    augment: Optional[Callable] = None  # applied to the batches of training inputs
    seed: int = 42
    hidden_sizes: tuple = (50, 200)
    num_layers: tuple = (*range(1, 11), 12, 14)
    data_root: Optional[str] = None


def to_input(x):
    """Images are stored as bytes to save memory"""
    return x.float() / 255 if x.dtype == torch.uint8 else x


def make_loader(dataset, batch_size, shuffle=False):
    sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
    # Fetches whole batches at once, which is much faster than collecting single points
    return DataLoader(dataset, sampler=BatchSampler(sampler, batch_size, drop_last=False), batch_size=None)


def init_weights(model):
    for layer in model.net:
        if isinstance(layer, nn.Linear):
            nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)


def run_epoch(model, loader, criterion, device, optimizer=None, augment=None):
    """Trains the model if an optimizer is given, otherwise only evaluates it"""
    training = optimizer is not None
    model.train(training)
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = to_input(x.to(device)), y.to(device)
            if augment is not None:
                x = augment(x)

            outputs = model(x)
            if isinstance(criterion, nn.BCEWithLogitsLoss):
                outputs = outputs.view(-1)
                loss = criterion(outputs, y.float())
                predicted = (outputs > 0).long()
            else:
                loss = criterion(outputs, y)
                predicted = outputs.argmax(1)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * len(y)
            correct += predicted.eq(y).sum().item()
            total += len(y)

    return running_loss / total, 100.0 * correct / total


def train(config, hidden_size, num_layers, splits, device):
    torch.manual_seed(config.seed)

    train_set, val_set, test_set = (TensorDataset(x, y) for x, y in splits)
    train_loader = make_loader(train_set, config.batch_size, shuffle=True)
    val_loader = make_loader(val_set, 2048)

    input_dim = train_set[0][0].numel()
    if config.num_outputs == 1:
        model = FCNetBinary(input_dim, hidden_size, num_layers).to(device)
        criterion = nn.BCEWithLogitsLoss()
    else:
        model = FCNet(input_dim, hidden_size, num_layers, config.num_outputs).to(device)
        criterion = nn.CrossEntropyLoss()
    init_weights(model)

    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs) if config.cosine else None

    best_val_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer, config.augment)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss, best_epoch, best_state = val_loss, epoch, copy.deepcopy(model.state_dict())

        print(f"[{hidden_size}x{num_layers}] Epoch [{epoch}/{config.epochs}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% "
              f"| Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%", flush=True)

        if config.patience is not None and epoch - best_epoch >= config.patience:
            break

    model.load_state_dict(best_state)

    # The final evaluation, without augmentation
    results = [run_epoch(model, make_loader(s, 2048), criterion, device) for s in (train_set, val_set, test_set)]
    print(f"RESULT {hidden_size}x{num_layers} best_epoch={best_epoch} " + " ".join(
        f"{split}_loss={loss:.4f} {split}_acc={acc:.2f}"
        for split, (loss, acc) in zip(("train", "val", "test"), results)), flush=True)

    return model, input_dim


def main(config, load_data):
    """load_data(data_root) returns the training, validation and test data as pairs of tensors (inputs, labels)"""
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=config.hidden_sizes)
    parser.add_argument("--num-layers", type=int, nargs="+", default=config.num_layers,
                        help="numbers of hidden layers")
    parser.add_argument("--epochs", type=int, default=config.epochs)
    parser.add_argument("--learning-rate", type=float, default=config.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=config.weight_decay)
    parser.add_argument("--no-augment", action="store_true", help="do not augment the training data")
    parser.add_argument("--seed", type=int, default=config.seed)
    parser.add_argument("--save-dir", default=config.save_dir)
    parser.add_argument("--data-root", default=config.data_root, help="where the original data is (or is downloaded to)")
    args = parser.parse_args()

    for key in ("epochs", "learning_rate", "weight_decay", "seed"):
        setattr(config, key, getattr(args, key))
    if args.no_augment:
        config.augment = None

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = load_data(args.data_root)
    for x, _ in splits:
        assert to_input(x).min() >= 0 and to_input(x).max() <= 1, "the inputs must be in [0,1]"
    print("Training, validation and test points:", *(len(y) for _, y in splits))

    for hidden_size in args.hidden_sizes:
        for num_layers in args.num_layers:
            model, input_dim = train(config, hidden_size, num_layers, splits, device)

            save_path = os.path.join(args.save_dir, f"{config.name}_{hidden_size}x{num_layers}.pth")
            torch.save({
                "model_state_dict": model.state_dict(),
                "input_dim": input_dim,
                "hidden_size": hidden_size,
                "num_layers": num_layers,
                "output_dim" if config.num_outputs == 1 else "num_classes": config.num_outputs,
            }, save_path)
            print(f"Model saved to: {save_path}", flush=True)


def split_randomly(x, y, sizes):
    """Splits the data into parts of the given sizes, always in the same way"""
    parts = torch.randperm(len(y), generator=torch.Generator().manual_seed(42)).split(sizes)
    return [(x[i], y[i]) for i in parts]


def load_csv(path):
    """All columns except the last one are the inputs, the last one is the class"""
    import pandas as pd
    df = pd.read_csv(path)
    return df.iloc[:, :-1], torch.LongTensor(df.iloc[:, -1].values.copy())
