import os

import pandas as pd
import numpy as np

from data.scripts.models.models import *
import torch
from pgd_counterfactual import *

import torch

# ---- helper: register hooks to capture post-ReLU activations ----
def get_activation_hook(activations_dict, name):
    def hook(module, input, output):
        # output is already post-activation (after ReLU)
        activations_dict[name] = output.detach()
    return hook

def register_relu_hooks(model):
    activations = {}
    handles = []

    # after l1 -> relu
    handles.append(model.relu.register_forward_hook(
        get_activation_hook(activations, 'relu1')))
    # but we reuse the same ReLU module; better to split the forward or hook at linear layers.
    # So instead we define a wrapper model below.

    return activations, handles

import torch
import torch.nn as nn

def get_layer_activations_generic(model, x):
    """
    Run a forward pass and return a dict of activations after each
    non-linear layer of specified types (default: ReLU).

    Args:
        model            : any feed-forward nn.Module
        x                : input tensor (batch, features)
        activation_types : tuple of activation classes to track

    Returns:
        activations: dict[name] = tensor (batch, features_after_layer)
                     name pattern: "act_{idx}_{module_class}"
    """
    model.eval()
    activations = {}
    curr = x

    # go through all submodules in forward order
    idx = 0
    # Check if model has a Sequential container
    if hasattr(model, 'net') and isinstance(model.net, torch.nn.Sequential):
        layers_to_iterate = model.net.children()
    else:
        layers_to_iterate = model.children()

    for module in layers_to_iterate:
        curr = module(curr)
        if isinstance(module, nn.Linear):
            name = f"act_{idx}_{module.__class__.__name__}"
            activations[name] = torch.relu(curr.detach())
            idx += 1

    return activations


def compare_activations_generic(model, x_orig, x_cf, threshold=0.0):
    """
    Compare activation patterns (zero vs >threshold) between original
    and counterfactual inputs, for any feed-forward model.

    Args:
        model            : nn.Module
        x_orig, x_cf     : inputs (batch=1, features)
        threshold        : > threshold means "active"

    Returns:
        changes: dict[layer_name] = {
                    'orig_active'    : bool mask (n_neurons,)
                    'cf_active'      : bool mask
                    'flipped_on_idx' : indices of 0 -> >0
                    'flipped_off_idx': indices of >0 -> 0
                    'any_change_idx' : indices where state differs
                    'not_flipped_on_idx' : indices of >0 -> >0
                    'not_flipped_off_idx': indices of 0 -> 0
                    'fixed_idx'      : indices with no change
                }
    """
    device = next(model.parameters()).device
    x_orig = x_orig.to(device)
    x_cf = x_cf.to(device)

    act_orig = get_layer_activations_generic(model, x_orig)
    act_cf   = get_layer_activations_generic(model, x_cf)

    changes = {}

    for layer_name in act_orig.keys():
        a_o = act_orig[layer_name].squeeze(0)  # (n_neurons,)
        a_c = act_cf[layer_name].squeeze(0)

        orig_active = a_o > threshold
        cf_active   = a_c > threshold

        flipped_on  = (~orig_active) & cf_active
        flipped_off = orig_active & (~cf_active)
        any_change  = orig_active ^ cf_active
        not_flipped_on  = orig_active & cf_active
        not_flipped_off = (~orig_active) & (~cf_active)


        changes[layer_name] = {
            'orig_active': orig_active,
            'cf_active': cf_active,
            'flipped_on_idx': torch.nonzero(flipped_on, as_tuple=False).flatten(),
            'flipped_off_idx': torch.nonzero(flipped_off, as_tuple=False).flatten(),
            'any_change_idx': torch.nonzero(any_change, as_tuple=False).flatten(),
            'not_flipped_on_idx': torch.nonzero(not_flipped_on, as_tuple=False).flatten(),
            'not_flipped_off_idx': torch.nonzero(not_flipped_off, as_tuple=False).flatten(),
            'fixed_idx': torch.nonzero(~any_change, as_tuple=False).flatten(),
        }

    return changes

########################

def compute_activation_changes(pytorchFile, samples_file, activations_changes_file, model_task, scaled):
    """
    For each sample in samples_file, compute a PGD counterfactual using the PyTorch model pytorchFile
    and write the (1-based) indices of neurons whose activation does not change
    (per hidden layer, each list terminated by 0) into activations_changes_file.

    Args:
        model_task : "mnist", "cifar", "gtsrb", "heart_attack", "obesity" (determines the PGD parameters)
        scaled     : whether the inputs are scaled to [0,1]
    """
    os.makedirs(os.path.dirname(activations_changes_file) or ".", exist_ok=True)
    # The samples are appended below
    open(activations_changes_file, "w").close()

    checkpoint = torch.load(pytorchFile, map_location=torch.device('cpu'))

    # Extract hyperparameters from checkpoint
    try:
        input_dim = checkpoint["input_dim"]
        hidden_size = checkpoint["hidden_size"]
        num_layers = checkpoint["num_layers"]
        try:
            num_classes = checkpoint["output_dim"]
        except KeyError:
            num_classes = checkpoint["num_classes"]
    except KeyError:
        # Fallback to default values if keys are not found
        print("Fail to load hyperparameters from checkpoint, using default values.")
        input_dim = 13
        hidden_size = 50
        num_layers = 2
        num_classes = 2

    print(f"\nModel: {pytorchFile} with parameters:")
    print(f"Input Dimension: {input_dim}")
    print(f"Hidden Size: {hidden_size}")
    print(f"Number of Layers: {num_layers}")
    print(f"Number of Classes: {num_classes}")

    # A binary classifier has a single output (e.g. heart_attack, adult), positive for the class 1
    binary_classifier = num_classes == 1
    print("==============================\n")

    model = FCNet(input_dim, hidden_size=hidden_size,
                  num_layers=num_layers, num_classes=num_classes)

    if scaled:
        norm_factor = 1
        clamp_min = 0.0
        clamp_max = 1.0
    else:
        if model_task in ['mnist', 'cifar', 'gtsrb']:
            norm_factor = 255
            clamp_max = 255.0
            clamp_min = 0.0

        elif model_task in ['obesity']:
            norm_factor = 2.5
            clamp_max = [1.0,4.16,2.45,0.49,0.4,1.12,1.71,2.39,7.6,1.63,4.31,2.27,2.15,1.46,1.31]
            clamp_min = [-1.0,-1.38,-2.62,-2.07,-2.54,-2.63,-2.19,-3.87,-0.14,-1.66,-0.24,-1.16,-1.08,-2.46,-1.98 ]
        else:# already normalized to [0,1]
            norm_factor = 1
            clamp_min = 0.0
            clamp_max = 1.0
            print("Warning: no normalization factor for this dataset.")

    # Load dataset
    df = pd.read_csv(samples_file)
    # lables = df['target']
    # df.drop('target', axis=1, inplace=True)


    # Load the state_dict into the model
    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except:
        state_dict = torch.load(pytorchFile, map_location=torch.device('cpu'))
        model.load_state_dict(state_dict)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    idx = 0 # sample index
    for row in df.itertuples(index=False):
        idx += 1
        pixels = np.array(row[:-1], dtype=np.float32)
        img_flat = torch.from_numpy(pixels).to(device).view(1, -1)

        with torch.no_grad():
            if binary_classifier:
                output = model(img_flat)
                orig_pred = (output > 0).long().squeeze(0)
                x_cf, cf_pred = pgd_counterfactual_binary(model,
                          img_flat,
                          true_label=orig_pred,
                          # target_label=target,
                          epsilon=0.3 * norm_factor,
                          step_size=0.01 * norm_factor,
                          num_steps=40,
                          clamp_min=clamp_min,
                          clamp_max=clamp_max,
                          targeted=False)
            else:
                orig_pred = model(img_flat).argmax(dim=1)
                # target = torch.tensor(7, device=device)  # e.g., want class 7
                x_cf, cf_pred = pgd_counterfactual(
                        model,
                        img_flat,
                        true_label=orig_pred,
                        # target_label=target,
                        epsilon=0.3 * norm_factor,
                        step_size=0.01 * norm_factor,
                        num_steps=40,
                        clamp_min=0.0,
                        clamp_max=norm_factor,
                        targeted=False
                )

        print("Original:", orig_pred.item(), "Counterfactual:", cf_pred.item())
        if cf_pred.item() == orig_pred.item():
            print("********** Failed to generate valid counterfactual. **********")
            continue

        # Print difference in input
        input_diff = x_cf - img_flat
        print("Input difference (L_inf):", torch.max(torch.abs(input_diff)).item())
        print("Input difference (L_2):", torch.norm(input_diff, p=2).item())

        changes = compare_activations_generic(model, img_flat, x_cf)

        # Print activation changes per layer
        for layer, info in changes.items():
            print(f"=== {layer} ===")
            print("flipped ON (0 -> >0):", info['flipped_on_idx'].tolist())
            print("flipped OFF (>0 -> 0):", info['flipped_off_idx'].tolist())
            print("any change:", info['any_change_idx'].tolist())

        # Append sample and per-layer any_change masks to `activation_changes.txt`
        # Place this inside the loop after `changes = compare_activations_generic(...)`
        with open(activations_changes_file, 'a') as out_f:
            out_f.write(f"{idx}\n")
            # sample_pixels = ','.join(str(int(p)) for p in row[:-1])
            # out_f.write(sample_pixels + "\n")

            for layer_idx, (layer_name, info) in enumerate(list(changes.items())[:-1]):
                # any_mask = (info['orig_active'] ^ info['cf_active']).to('cpu').numpy().astype(int)
                line = ' '.join(str(x+1) for x in info['fixed_idx'].tolist())
                out_f.write(line + " 0" + "\n")

            # separate samples
            out_f.write("\n")


if __name__ == "__main__":
    ########################
    # Hyperparameters
    ########################
    model_task = "heart_attack"  # options: "mnist", "cifar", "gtsrb", "heart_attack", "obesity"
    scaled = False

    for num_layers in range(10, 11):
        hidden_layers_size = 200
        pytorchFile = f"data/models/{model_task}/{model_task}_{hidden_layers_size}x{num_layers}.pth"
        activations_changes_file = f'data/activation_change/{model_task}/activation_{model_task}_{hidden_layers_size}x{num_layers}.txt'
        samples_file = f"data/datasets/{model_task}/{model_task}_s100_scaled.csv"

        compute_activation_changes(pytorchFile, samples_file, activations_changes_file, model_task, scaled)
