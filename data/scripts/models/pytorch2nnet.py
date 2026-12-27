"""Convert the trained .pth networks to .nnet.

Usage (from the repository root):
    PYTHONPATH=. python data/scripts/models/pytorch2nnet.py gtsrb
    PYTHONPATH=. python data/scripts/models/pytorch2nnet.py mnist --hidden-sizes 200 --num-layers 9 10

The input bounds are [0,1], as the networks are trained on inputs in this range.
"""
import argparse

import torch

from models import FCNet, FCNetBinary
from python_scripts.nnet_utils.writeNNet import writeNNet

# The directories in data/models that are not named as the networks
model_dirs = {"cifar": "cifar10"}


def pytorch2nnet(model, nnetFile, input_min=-1000000, input_max=1000000):
    # Extract weights and biases from the model
    weights = []
    biases = []

    # Check if model has a Sequential container
    if hasattr(model, 'net') and isinstance(model.net, torch.nn.Sequential):
        layers_to_iterate = model.net.children()
    else:
        layers_to_iterate = model.children()

    for layer in layers_to_iterate:
        if isinstance(layer, torch.nn.Linear):
            weights.append(layer.weight.data.numpy())
            biases.append(layer.bias.data.numpy())

    # Determine the number of inputs and outputs
    num_inputs = weights[0].shape[1]
    num_outputs = biases[-1].shape[0]

    # Min and max values used to bound the inputs
    if isinstance(input_min, (int, float)):
        input_mins = [input_min for _ in range(num_inputs)]
    else:
        input_mins = input_min
    if isinstance(input_max, (int, float)):
        input_maxes = [input_max for _ in range(num_inputs)]
    else:
        input_maxes = input_max

    # Mean and range values for normalizing the inputs and outputs
    means = [0 for _ in range(num_inputs + num_outputs)]
    ranges = [1 for _ in range(num_inputs + num_outputs)]

    # Convert the file
    writeNNet(weights, biases, input_mins, input_maxes, means, ranges, nnetFile)


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu")
    sizes = checkpoint["input_dim"], checkpoint["hidden_size"], checkpoint["num_layers"]
    # The networks with a single output (heart_attack) store output_dim instead of num_classes
    num_outputs = checkpoint["num_classes"] if "num_classes" in checkpoint else checkpoint["output_dim"]
    model = FCNetBinary(*sizes) if num_outputs == 1 else FCNet(*sizes, num_outputs)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("task", choices=["cifar", "gtsrb", "heart_attack", "mnist", "obesity"])
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[50, 200])
    parser.add_argument("--num-layers", type=int, nargs="+", default=[*range(1, 11), 12, 14],
                        help="numbers of hidden layers")
    parser.add_argument("--models-dir", help="default: data/models/<directory of the task>")
    args = parser.parse_args()
    models_dir = args.models_dir or f"data/models/{model_dirs.get(args.task, args.task)}"

    for hidden_size in args.hidden_sizes:
        for num_layers in args.num_layers:
            path = f"{models_dir}/{args.task}_{hidden_size}x{num_layers}"
            pytorch2nnet(load_model(f"{path}.pth"), f"{path}.nnet", input_min=0, input_max=1)
            print(f"Converted {path}.pth")
