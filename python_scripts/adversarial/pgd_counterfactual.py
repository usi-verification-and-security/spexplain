import torch
import torch.nn.functional as F

def _to_bounds(val, ref, device):
    if isinstance(val, (list, tuple)):
        t = torch.tensor(val, device=device, dtype=ref.dtype)
        return t.view_as(ref)
    if isinstance(val, torch.Tensor):
        return val.to(device=device, dtype=ref.dtype).view_as(ref)
    return torch.full_like(ref, float(val), device=device)

def pgd_counterfactual(
        model,
        x,
        true_label=None,
        target_label=None,
        epsilon=0.3,
        step_size=0.01,
        num_steps=40,
        clamp_min=0.0,
        clamp_max=1.0,
        targeted=False
):
    """
    Compute a PGD-based counterfactual for a single MNIST input x.

    Args:
        model         : instance of Mnist6xS (already in eval() mode, on same device as x)
        x             : input tensor of shape (1, 784) or (1, 1, 28, 28), values in [0,1]
        true_label    : scalar long tensor with original class (for sanity checks, optional)
        target_label  : scalar long tensor with desired class (required if targeted=True)
        epsilon       : L_inf radius of allowed perturbation
        step_size     : PGD step size (alpha)
        num_steps     : number of PGD iterations
        clamp_min/max : pixel range after perturbation
        targeted      : if True, push towards target_label; else push away from true_label

    Returns:
        x_cf          : counterfactual input tensor
        y_pred        : predicted label for x_cf
    """

    device = x.device
    model.eval()

    # Ensure shape is (1, 784) for this fully-connected network
    if x.dim() == 4:            # (N, C, H, W) -> (N, 784)
        x_flat = x.view(x.size(0), -1)
    else:
        x_flat = x.clone()

    x_orig = x_flat.detach()
    x_adv = x_orig.clone()

    if targeted and target_label is None:
        raise ValueError("target_label must be provided for targeted PGD counterfactual.")

    if targeted:
        y = target_label.view(1).to(device)
    else:
        if true_label is None:
            # If no true label, take current model prediction as the 'true'
            with torch.no_grad():
                y = model(x_orig).argmax(dim=1)
        else:
            y = true_label.view(1).to(device)
    clamp_min_t = _to_bounds(clamp_min, x_orig, device)
    clamp_max_t = _to_bounds(clamp_max, x_orig, device)
    for _ in range(num_steps):
        # x_adv.requires_grad_(True)

        # logits = model(x_adv)  # shape (1, 10)

        if targeted:
            with torch.enable_grad():
                x_adv.requires_grad_(True)
                logits = model(x_adv)
                loss = F.cross_entropy(logits, y)
                grad = torch.autograd.grad(loss, x_adv)[0]
            x_adv = x_adv - step_size * torch.sign(grad)
        else:
            with torch.enable_grad():
                x_adv.requires_grad_(True)
                logits = model(x_adv)
                loss = F.cross_entropy(logits, y)
                grad = torch.autograd.grad(loss, x_adv)[0]
            x_adv = x_adv + step_size * torch.sign(grad)


        # Project into L_inf ball around x_orig
        perturbation = torch.clamp(x_adv - x_orig, -epsilon, epsilon)
        x_adv = x_orig + perturbation

        # Keep in valid pixel range
        x_adv = torch.clamp(x_adv, clamp_min_t, clamp_max_t).detach()

# Final prediction
    with torch.no_grad():
        y_pred = model(x_adv).argmax(dim=1)

    return x_adv, y_pred

def predicted_class(logits):
    """Also for networks with a single output, which predict class 1 if it is positive"""
    return (logits > 0).long().view(-1) if logits.shape[1] == 1 else logits.argmax(dim=1)


def margin_loss(logits, y):
    """How much the best other class exceeds the class y; positive if the prediction is not y.

    Unlike the cross-entropy, its gradient does not vanish if the network is very confident.
    """
    if logits.shape[1] == 1:
        return (-logits if y.item() == 1 else logits).sum()
    others = logits.masked_fill(F.one_hot(y, logits.shape[1]).bool(), float("-inf"))
    return (others.max(dim=1).values - logits.gather(1, y.view(-1, 1)).view(-1)).sum()


def pgd_counterfactual_margin(
        model, x, true_label,
        epsilon=0.3, step_size=0.01, num_steps=40,
        clamp_min=0.0, clamp_max=1.0, n_restarts=20, seed=0
):
    """
    Untargeted PGD that maximizes the margin loss, for samples where the cross-entropy fails.
    It starts in x and then, if it finds no counterfactual, in up to n_restarts random points
    of the same L_inf ball. The result for a sample does not depend on the other samples.

    Returns:
        x_cf, y_pred  : as pgd_counterfactual
        restart       : 0 if started in x, otherwise the number of the random start
    """
    x_orig = x.detach()
    y = true_label.view(1)
    clamp_min_t = _to_bounds(clamp_min, x_orig, x.device)
    clamp_max_t = _to_bounds(clamp_max, x_orig, x.device)
    generator = torch.Generator().manual_seed(seed)

    for restart in range(n_restarts + 1):
        x_adv = x_orig.clone()
        if restart > 0:
            noise = 2 * torch.rand(x_orig.shape, generator=generator).to(x_orig) - 1
            x_adv = torch.clamp(x_orig + epsilon * noise, clamp_min_t, clamp_max_t)

        for _ in range(num_steps):
            with torch.enable_grad():
                x_adv.requires_grad_(True)
                grad = torch.autograd.grad(margin_loss(model(x_adv), y), x_adv)[0]
            perturbation = torch.clamp(x_adv.detach() + step_size * torch.sign(grad) - x_orig, -epsilon, epsilon)
            x_adv = torch.clamp(x_orig + perturbation, clamp_min_t, clamp_max_t)

        with torch.no_grad():
            y_pred = predicted_class(model(x_adv))
        if y_pred.item() != y.item():
            break

    return x_adv, y_pred, restart


def pgd_counterfactual_multi_restart(
        model, x, true_label, target_label,
        epsilon=0.3, step_size=0.03, num_steps=100,
        n_restarts=5, clamp_min=0.0, clamp_max=1.0
):
    device = x.device
    model.eval()
    x_orig = x.detach()

    best_x_adv = x_orig.clone()
    best_success = False

    y_target = target_label.view(1).to(device)

    for _ in range(n_restarts):
        # random start in L_inf ball
        x_adv = x_orig + torch.empty_like(x_orig).uniform_(-epsilon, epsilon)
        x_adv = torch.clamp(x_adv, clamp_min, clamp_max)

        for _ in range(num_steps):
            x_adv.requires_grad_(True)
            logits = model(x_adv)
            loss = F.cross_entropy(logits, y_target)
            grad = torch.autograd.grad(loss, x_adv)[0]
            x_adv = x_adv - step_size * torch.sign(grad)

            delta = torch.clamp(x_adv - x_orig, -epsilon, epsilon)
            x_adv = torch.clamp(x_orig + delta, clamp_min, clamp_max).detach()

        with torch.no_grad():
            pred = model(x_adv).argmax(dim=1)
        if pred.item() == y_target.item():
            best_x_adv = x_adv
            best_success = True
            break  # early exit if you just need one CF

    return best_x_adv, best_success

def pgd_counterfactual_binary(
        model,
        x,
        true_label=None,
        target_label=None,
        epsilon=0.3,
        step_size=0.01,
        num_steps=40,
        clamp_min=0.0,
        clamp_max=1.0,
        targeted=False,
):
    device = x.device
    model.eval()

    x_orig = x.detach()
    x_adv = x_orig.clone()

    # Determine labels
    if targeted:
        if target_label is None:
            raise ValueError("target_label must be provided for targeted PGD.")
        y = torch.as_tensor(target_label, device=device).view(-1).float()
    else:
        if true_label is None:
            with torch.no_grad():
                logits0 = model(x_orig)
                y = (logits0 > 0).long().view(-1).float()
        else:
            y = torch.as_tensor(true_label, device=device).view(-1).float()

    bce = torch.nn.BCEWithLogitsLoss(reduction="mean")

    for _ in range(num_steps):
        with torch.enable_grad():
            x_adv.requires_grad_(True)
            logits = model(x_adv)
            loss = bce(logits.view(-1), y)
            grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]

        # PGD update
        if targeted:
            x_adv = x_adv - step_size * torch.sign(grad)
        else:
            x_adv = x_adv + step_size * torch.sign(grad)

        # Project and clamp
        delta = torch.clamp(x_adv - x_orig, -epsilon, epsilon)
        x_adv = torch.clamp(x_orig + delta, clamp_min, clamp_max).detach()

    with torch.no_grad():
        logits_cf = model(x_adv)
        y_pred = (logits_cf > 0).long().view(-1)

    return x_adv, y_pred


