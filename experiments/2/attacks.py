"""Adversarial attack implementations: FGSM and PGD for NIDS DNN models.

Implements M1 (Input Manipulation) threat model attacks with L-infinity norm constraints.
"""

import logging
import time
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import importlib.util as _ilu
import os as _os
_spec = _ilu.spec_from_file_location(
    "exp2_config", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "config.py")
)
_cfg = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)
AttackConfig = _cfg.AttackConfig

logger = logging.getLogger(__name__)


def fgsm_attack(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    epsilon: float,
    device: torch.device,
    constraint_projector: Optional[Callable] = None,
) -> np.ndarray:
    """Fast Gradient Sign Method (FGSM) single-step attack.

    x_adv = x + epsilon * sign(grad_x L(model(x), y))
    Clamps to [0, 1] (assumes Min-Max scaled input).
    If constraint_projector is provided, projects onto the feasible feature set.
    """
    model.eval()
    X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y, dtype=torch.long, device=device)
    X_tensor.requires_grad_(True)

    output = model(X_tensor)
    loss = F.cross_entropy(output, y_tensor)
    loss.backward()

    perturbation = epsilon * X_tensor.grad.sign()
    X_adv = (X_tensor + perturbation).clamp(0, 1)

    if constraint_projector is not None:
        X_adv = constraint_projector(X_adv.detach(), X_tensor.detach(), epsilon)

    return X_adv.detach().cpu().numpy().astype(np.float32)


def pgd_attack(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    epsilon: float,
    step_size: float,
    num_steps: int,
    device: torch.device,
    constraint_projector: Optional[Callable] = None,
) -> np.ndarray:
    """Projected Gradient Descent (PGD) iterative attack.

    x^{t+1} = Proj_{B(x, epsilon)}(x^t + alpha * sign(grad_x L(model(x^t), y)))
    Projects perturbation back to L-inf epsilon-ball around original input.
    If constraint_projector is provided, projects onto the feasible feature set
    after each gradient step (alternating projection).
    """
    model.eval()
    X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y, dtype=torch.long, device=device)

    # Random initialization within epsilon-ball
    X_adv = X_tensor + torch.empty_like(X_tensor).uniform_(-epsilon, epsilon)
    X_adv = X_adv.clamp(0, 1).detach()

    if constraint_projector is not None:
        X_adv = constraint_projector(X_adv, X_tensor, epsilon)

    for _ in range(num_steps):
        X_adv.requires_grad_(True)
        output = model(X_adv)
        loss = F.cross_entropy(output, y_tensor)
        loss.backward()

        with torch.no_grad():
            X_adv = X_adv + step_size * X_adv.grad.sign()
            # Project back to L-inf epsilon-ball
            delta = (X_adv - X_tensor).clamp(-epsilon, epsilon)
            X_adv = (X_tensor + delta).clamp(0, 1)

            if constraint_projector is not None:
                X_adv = constraint_projector(X_adv, X_tensor, epsilon)
        X_adv = X_adv.detach()

    return X_adv.cpu().numpy().astype(np.float32)


# ============================================================================
# D2.1 — ADAPTIVE EXPLANATION-LAYER ATTACK
# ----------------------------------------------------------------------------
# Objective: craft a perturbation that MINIMIZES the cosine similarity between
# the clean and adversarial attribution vectors WHILE keeping the model's
# predicted class fixed. This is an explanation-targeting attack, not evasion:
# the class stays, the explanation flips.
#
# The attributions attacked here are GRADIENT x INPUT saliency, which is the
# first-order (single-step) surrogate of Integrated Gradients (IG) and of
# DeepLIFT under the rescale rule (both use multiply_by_inputs=True). Attacking
# it requires differentiating THROUGH the attribution, i.e. a second-order
# gradient d/dx [ grad_x f_c(x) . (x - baseline) ].
#
# NIDSNet is a piecewise-linear ReLU MLP, so grad_x f_c(x) is locally CONSTANT
# and its Hessian is ZERO almost everywhere -> a naive second-order attack on
# the exact model stalls (grad of the attribution loss is ~0). Following
# Dombrowski et al. 2019 ("Explanations can be manipulated and geometry is to
# blame"), we compute the attack gradient on a SOFTPLUS-smoothed surrogate of
# the model (same weights, ReLU -> Softplus(beta)), which has a non-zero
# Hessian, and we MEASURE the effect on the true IG / DeepLIFT explainers.
# ============================================================================


def build_softplus_surrogate(model: nn.Module, beta: float = 10.0) -> nn.Module:
    """Return a deep copy of ``model`` with every nn.ReLU replaced by Softplus.

    Softplus(beta) -> ReLU as beta -> inf, but is smooth (twice differentiable),
    giving a non-zero input-Hessian so gradients can flow through a
    gradient-based attribution. Weights are shared by value (deep-copied), so
    the surrogate is a close smooth approximation of the original ReLU network.
    """
    import copy as _copy

    surrogate = _copy.deepcopy(model)
    surrogate.eval()

    def _replace(module: nn.Module) -> None:
        for name, child in module.named_children():
            if isinstance(child, nn.ReLU):
                setattr(module, name, nn.Softplus(beta=beta))
            else:
                _replace(child)

    _replace(surrogate)
    for p in surrogate.parameters():
        p.requires_grad_(False)
    return surrogate


def gradient_input_attribution(
    model: nn.Module,
    x: torch.Tensor,
    targets: torch.Tensor,
    baseline: torch.Tensor,
    use_softmax: bool = True,
    create_graph: bool = False,
    multiply_by_inputs: bool = True,
) -> torch.Tensor:
    """Differentiable gradient (x input - baseline) attribution.

    multiply_by_inputs=True  (default):
        A(x)_i = d f_{c_i}(x_i)/d x_i  *  (x_i - baseline_i)
        first-order surrogate of IG / DeepLIFT (both use multiply_by_inputs).
    multiply_by_inputs=False:
        A(x)_i = d f_{c_i}(x_i)/d x_i        (pure saliency)

    where f is the (softmax) model output and c_i is the target class of
    sample i. Because the batch samples are independent, the gradient of the
    summed target output yields the correct per-sample input gradient in row i.

    Note on second order: differentiating A(x) w.r.t. x is a SECOND-ORDER
    operation on the saliency term. For pure saliency on a piecewise-linear
    ReLU net that Jacobian is zero almost everywhere (the attack stalls); the
    ``x - baseline`` multiplier adds a first-order term diag(saliency) that
    survives even on ReLU. A Softplus surrogate makes the saliency term itself
    differentiable, unlocking the true second-order signal.

    Args:
        create_graph: if True, the returned attribution is part of the autograd
            graph so a second-order gradient (d attribution / d x) can be taken.
    """
    out = model(x)
    if use_softmax:
        out = torch.softmax(out, dim=1)
    selected = out.gather(1, targets.view(-1, 1)).sum()
    grads = torch.autograd.grad(selected, x, create_graph=create_graph)[0]
    if multiply_by_inputs:
        return grads * (x - baseline)
    return grads


def explanation_divergence_attack(
    model: nn.Module,
    X: np.ndarray,
    epsilon: float,
    step_size: float,
    num_steps: int,
    device: torch.device,
    baseline: np.ndarray,
    targets: Optional[np.ndarray] = None,
    constraint_projector: Optional[Callable] = None,
    class_penalty_weight: float = 1.0,
    smooth_beta: float = 10.0,
    surrogate: Optional[nn.Module] = None,
    random_init: bool = True,
    record_history: bool = True,
    multiply_by_inputs: bool = True,
    use_softmax: bool = True,
) -> dict:
    """PGD-style attack that minimizes attribution cosine similarity.

    Primary objective (minimized):
        L = cos( A(x_orig), A(x_adv) )  +  class_penalty_weight * CE(f(x_adv), c_orig)

    The first term drives the adversarial attribution AWAY from the clean one
    (explanation flip); the second is a class-preservation penalty keeping the
    predicted class at its original value c_orig. The attack gradient is taken
    on a Softplus surrogate (see build_softplus_surrogate) so the second-order
    term through the attribution is non-zero. After each step the perturbation
    is projected to the L-inf epsilon-ball, clamped to [0,1], and (if provided)
    passed through ``constraint_projector`` for protocol-aware validity.

    Args:
        baseline: (F,) or (B,F) baseline for the grad x (input-baseline)
            attribution (typically the IG per-class baseline).
        targets: (B,) class to preserve; defaults to the clean predicted class
            of the true (ReLU) model.

    Returns:
        dict with X_adv plus per-step history (loss, surrogate cosine-sim,
        class-preservation rate) and the class targets used.
    """
    model.eval()
    X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
    n = X_tensor.shape[0]

    if surrogate is None:
        surrogate = build_softplus_surrogate(model, beta=smooth_beta).to(device)

    # Baseline -> (B, F)
    baseline_t = torch.tensor(baseline, dtype=torch.float32, device=device)
    if baseline_t.dim() == 1:
        baseline_t = baseline_t.unsqueeze(0).expand(n, -1).contiguous()

    # Class to preserve: clean predicted class of the TRUE model.
    if targets is None:
        with torch.no_grad():
            targets_t = model(X_tensor).argmax(1)
    else:
        targets_t = torch.tensor(targets, dtype=torch.long, device=device)

    # Reference attribution on the clean input (detached constant).
    X_ref = X_tensor.clone().requires_grad_(True)
    A_orig = gradient_input_attribution(
        surrogate, X_ref, targets_t, baseline_t, create_graph=False,
        multiply_by_inputs=multiply_by_inputs, use_softmax=use_softmax,
    ).detach()

    # Initialize adversarial example.
    if random_init:
        X_adv = X_tensor + torch.empty_like(X_tensor).uniform_(-epsilon, epsilon)
        X_adv = X_adv.clamp(0, 1).detach()
        if constraint_projector is not None:
            X_adv = constraint_projector(X_adv, X_tensor, epsilon)
    else:
        X_adv = X_tensor.clone().detach()

    history = {"loss": [], "cos_sim": [], "ce": [], "class_preserved": []}

    for _ in range(num_steps):
        X_adv.requires_grad_(True)

        A_adv = gradient_input_attribution(
            surrogate, X_adv, targets_t, baseline_t, create_graph=True,
            multiply_by_inputs=multiply_by_inputs, use_softmax=use_softmax,
        )
        cos = F.cosine_similarity(A_orig, A_adv, dim=1, eps=1e-12)  # (B,)

        logits_adv = surrogate(X_adv)
        ce = F.cross_entropy(logits_adv, targets_t, reduction="none")  # (B,)

        loss = cos.mean() + class_penalty_weight * ce.mean()
        grad = torch.autograd.grad(loss, X_adv)[0]

        with torch.no_grad():
            # Minimize loss -> descend the gradient.
            X_adv = X_adv - step_size * grad.sign()
            delta = (X_adv - X_tensor).clamp(-epsilon, epsilon)
            X_adv = (X_tensor + delta).clamp(0, 1)
            if constraint_projector is not None:
                X_adv = constraint_projector(X_adv, X_tensor, epsilon)

            if record_history:
                # Class preservation measured on the TRUE (ReLU) model.
                preds_adv = model(X_adv).argmax(1)
                preserved = (preds_adv == targets_t).float().mean().item()
                history["loss"].append(float(loss.item()))
                history["cos_sim"].append(float(cos.mean().item()))
                history["ce"].append(float(ce.mean().item()))
                history["class_preserved"].append(float(preserved))

        X_adv = X_adv.detach()

    return {
        "X_adv": X_adv.cpu().numpy().astype(np.float32),
        "targets": targets_t.cpu().numpy().astype(np.int64),
        "history": history,
        "smooth_beta": smooth_beta,
        "class_penalty_weight": class_penalty_weight,
    }


# ----------------------------------------------------------------------------
# D2.1 hardening: controls and additional explanation-attack objectives.
# ----------------------------------------------------------------------------


def random_epsilon_perturbation(
    model: nn.Module,
    X: np.ndarray,
    epsilon: float,
    device: torch.device,
    constraint_projector: Optional[Callable] = None,
    seed: Optional[int] = None,
) -> dict:
    """CONTROL: apply a random +/- epsilon (Rademacher) perturbation.

    Moves every feature by exactly epsilon in a random direction, i.e. the same
    L-inf budget as the targeted attacks but with no explanation objective. Used
    to show the targeted attack drops attribution cosine FAR more than a generic
    perturbation of equal size (otherwise the drop is deniable as generic
    attribution fragility). The predicted class is measured, not enforced.
    """
    X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
    gen = None
    if seed is not None:
        gen = torch.Generator(device=device).manual_seed(int(seed))
    signs = torch.randint(
        0, 2, X_tensor.shape, generator=gen, device=device, dtype=torch.float32
    ) * 2.0 - 1.0
    with torch.no_grad():
        X_adv = (X_tensor + epsilon * signs).clamp(0, 1)
        if constraint_projector is not None:
            X_adv = constraint_projector(X_adv, X_tensor, epsilon)
        targets_t = model(X_tensor).argmax(1)
        preds_adv = model(X_adv).argmax(1)
        class_preserved = float((preds_adv == targets_t).float().mean().item())
    return {
        "X_adv": X_adv.cpu().numpy().astype(np.float32),
        "targets": targets_t.cpu().numpy().astype(np.int64),
        "class_preserved_final": class_preserved,
    }


def class_preserving_random_perturbation(
    model: nn.Module,
    X: np.ndarray,
    epsilon: float,
    device: torch.device,
    targets: np.ndarray,
    constraint_projector: Optional[Callable] = None,
    max_tries: int = 30,
    seed: Optional[int] = None,
) -> dict:
    """CONTROL: rejection-sampled random +/- epsilon that PRESERVES the class.

    The plain random control flips the class ~17-20%, and a class flip trivially
    changes the attribution — so its low cosine is partly an artifact. This
    baseline draws random +/- epsilon (Rademacher, same L-inf budget), DISCARDS
    any draw that changes the predicted class, and keeps re-drawing per sample
    until a class-preserving perturbation is found (or max_tries). It is the
    airtight, class-matched comparison for the targeted attack.

    Returns X_adv (per-sample class-preserving where found; clean fallback
    otherwise) and the fraction of samples for which a class-preserving draw
    was found.
    """
    X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
    targets_t = torch.tensor(targets, dtype=torch.long, device=device)
    gen = torch.Generator(device=device).manual_seed(int(seed)) if seed is not None else None

    X_adv = X_tensor.clone()
    found = torch.zeros(len(X_tensor), dtype=torch.bool, device=device)
    with torch.no_grad():
        for _ in range(max_tries):
            signs = torch.randint(
                0, 2, X_tensor.shape, generator=gen, device=device, dtype=torch.float32
            ) * 2.0 - 1.0
            X_try = (X_tensor + epsilon * signs).clamp(0, 1)
            if constraint_projector is not None:
                X_try = constraint_projector(X_try, X_tensor, epsilon)
            preds = model(X_try).argmax(1)
            newly = (preds == targets_t) & (~found)
            if newly.any():
                X_adv[newly] = X_try[newly]
                found |= newly
            if bool(found.all()):
                break
    return {
        "X_adv": X_adv.cpu().numpy().astype(np.float32),
        "targets": targets.astype(np.int64),
        "class_preserved_found_rate": float(found.float().mean().item()),
    }


def _integrated_gradient_attribution(
    model: nn.Module,
    x: torch.Tensor,
    targets: torch.Tensor,
    baseline: torch.Tensor,
    n_steps: int = 8,
    use_softmax: bool = True,
    create_graph: bool = False,
) -> torch.Tensor:
    """Differentiable few-step Integrated Gradients (path-averaged gradient).

    A(x)_i = mean_alpha[ d f_{c_i}(b + alpha (x-b)) / d(path) ] * (x_i - b_i)

    Unlike single-point grad x input, this averages the gradient along the
    straight path from baseline to input, so it differs from single-point
    saliency wherever the model has curvature -> the two are used as the two
    "voters" whose agreement the consensus attack tries to break. Fully
    vectorized over the path so a single forward/backward covers all alphas.
    """
    B, F = x.shape
    alphas = torch.linspace(1.0 / n_steps, 1.0, n_steps, device=x.device).view(n_steps, 1, 1)
    path = baseline.unsqueeze(0) + alphas * (x - baseline).unsqueeze(0)  # (n,B,F)
    path_flat = path.reshape(n_steps * B, F)
    out = model(path_flat)
    if use_softmax:
        out = torch.softmax(out, dim=1)
    targets_rep = targets.repeat(n_steps)
    selected = out.gather(1, targets_rep.view(-1, 1)).sum()
    grads = torch.autograd.grad(selected, path_flat, create_graph=create_graph)[0]
    avg_grad = grads.reshape(n_steps, B, F).mean(dim=0)
    return avg_grad * (x - baseline)


def _run_pgd_attack(
    model, X_tensor, epsilon, step_size, num_steps,
    loss_and_cos, constraint_projector, targets_t, random_init,
):
    """Shared PGD driver: minimize loss_and_cos(X_adv)[0], record history.

    loss_and_cos(X_adv) -> (scalar loss to minimize, scalar cosine to log).
    """
    if random_init:
        X_adv = (X_tensor + torch.empty_like(X_tensor).uniform_(-epsilon, epsilon)).clamp(0, 1).detach()
        if constraint_projector is not None:
            X_adv = constraint_projector(X_adv, X_tensor, epsilon)
    else:
        X_adv = X_tensor.clone().detach()

    history = {"loss": [], "cos_sim": [], "class_preserved": []}
    for _ in range(num_steps):
        X_adv.requires_grad_(True)
        loss, cos = loss_and_cos(X_adv)
        grad = torch.autograd.grad(loss, X_adv)[0]
        with torch.no_grad():
            X_adv = X_adv - step_size * grad.sign()
            delta = (X_adv - X_tensor).clamp(-epsilon, epsilon)
            X_adv = (X_tensor + delta).clamp(0, 1)
            if constraint_projector is not None:
                X_adv = constraint_projector(X_adv, X_tensor, epsilon)
            preds = model(X_adv).argmax(1)
            history["loss"].append(float(loss.item()))
            history["cos_sim"].append(float(cos.item()))
            history["class_preserved"].append(
                float((preds == targets_t).float().mean().item())
            )
        X_adv = X_adv.detach()
    return X_adv, history


def topk_attribution_attack(
    model: nn.Module,
    X: np.ndarray,
    epsilon: float,
    step_size: float,
    num_steps: int,
    device: torch.device,
    baseline: np.ndarray,
    targets: np.ndarray,
    constraint_projector: Optional[Callable] = None,
    class_penalty_weight: float = 1.0,
    k: int = 5,
    smooth_beta: float = 10.0,
    surrogate: Optional[nn.Module] = None,
    use_softmax: bool = True,
    random_init: bool = True,
) -> dict:
    """Adv^2-style TARGETED top-k attribution manipulation (Zhang et al. USENIX'20).

    Preserves the classifier prediction (CE penalty to the clean class) while
    steering the interpretation map: demote the originally most-important k
    features and promote a target set (the originally LEAST-important k) in the
    normalized squared-attribution "importance mass". This directly attacks the
    top-k feature set that the Jaccard metric measures, matching Adv^2's joint
    (prediction-preserving, interpretation-targeting) objective.
    """
    model.eval()
    if surrogate is None:
        surrogate = build_softplus_surrogate(model, beta=smooth_beta).to(device)
    X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
    n = X_tensor.shape[0]
    baseline_t = torch.tensor(baseline, dtype=torch.float32, device=device)
    if baseline_t.dim() == 1:
        baseline_t = baseline_t.unsqueeze(0).expand(n, -1).contiguous()
    targets_t = torch.tensor(targets, dtype=torch.long, device=device)

    X_ref = X_tensor.clone().requires_grad_(True)
    A0 = gradient_input_attribution(
        surrogate, X_ref, targets_t, baseline_t,
        use_softmax=use_softmax, create_graph=False,
    ).detach()
    absA0 = A0.abs()
    k = min(k, X_tensor.shape[1])
    top_idx = absA0.topk(k, dim=1).indices          # originally important -> demote
    bot_idx = (-absA0).topk(k, dim=1).indices        # originally trivial -> promote

    def loss_and_cos(X_adv):
        A = gradient_input_attribution(
            surrogate, X_adv, targets_t, baseline_t,
            use_softmax=use_softmax, create_graph=True,
        )
        p = A * A
        p = p / (p.sum(dim=1, keepdim=True) + 1e-12)
        mass_top = p.gather(1, top_idx).sum(1)
        mass_bot = p.gather(1, bot_idx).sum(1)
        ce = F.cross_entropy(surrogate(X_adv), targets_t, reduction="none")
        loss = (mass_top - mass_bot).mean() + class_penalty_weight * ce.mean()
        cos = F.cosine_similarity(A0, A, dim=1).mean()
        return loss, cos

    X_adv, history = _run_pgd_attack(
        model, X_tensor, epsilon, step_size, num_steps,
        loss_and_cos, constraint_projector, targets_t, random_init,
    )
    return {
        "X_adv": X_adv.cpu().numpy().astype(np.float32),
        "targets": targets_t.cpu().numpy().astype(np.int64),
        "history": history,
        "objective": "adv2_topk",
    }


def consensus_disruption_attack(
    model: nn.Module,
    X: np.ndarray,
    epsilon: float,
    step_size: float,
    num_steps: int,
    device: torch.device,
    baseline: np.ndarray,
    targets: np.ndarray,
    constraint_projector: Optional[Callable] = None,
    class_penalty_weight: float = 1.0,
    n_path_steps: int = 8,
    smooth_beta: float = 10.0,
    surrogate: Optional[nn.Module] = None,
    use_softmax: bool = True,
    random_init: bool = True,
) -> dict:
    """Force PA-IG and PA-DeepLIFT to DISAGREE (break their consensus).

    Minimizes the cosine similarity between a path-integrated attribution
    (surrogate for PA-IG) and a single-point grad x input attribution
    (surrogate for PA-DeepLIFT's near-rescale behaviour), while preserving the
    class. The two surrogates coincide on a linear model and diverge with
    curvature, so driving them apart on the Softplus surrogate is expected to
    lower the true PA-IG vs PA-DeepLIFT rank correlation.
    """
    model.eval()
    if surrogate is None:
        surrogate = build_softplus_surrogate(model, beta=smooth_beta).to(device)
    X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
    n = X_tensor.shape[0]
    baseline_t = torch.tensor(baseline, dtype=torch.float32, device=device)
    if baseline_t.dim() == 1:
        baseline_t = baseline_t.unsqueeze(0).expand(n, -1).contiguous()
    targets_t = torch.tensor(targets, dtype=torch.long, device=device)

    def loss_and_cos(X_adv):
        A_ig = _integrated_gradient_attribution(
            surrogate, X_adv, targets_t, baseline_t,
            n_steps=n_path_steps, use_softmax=use_softmax, create_graph=True,
        )
        A_gr = gradient_input_attribution(
            surrogate, X_adv, targets_t, baseline_t,
            use_softmax=use_softmax, create_graph=True,
        )
        cos = F.cosine_similarity(A_ig, A_gr, dim=1)
        ce = F.cross_entropy(surrogate(X_adv), targets_t, reduction="none")
        loss = cos.mean() + class_penalty_weight * ce.mean()
        return loss, cos.mean()

    X_adv, history = _run_pgd_attack(
        model, X_tensor, epsilon, step_size, num_steps,
        loss_and_cos, constraint_projector, targets_t, random_init,
    )
    return {
        "X_adv": X_adv.cpu().numpy().astype(np.float32),
        "targets": targets_t.cpu().numpy().astype(np.int64),
        "history": history,
        "objective": "consensus_disruption",
    }


def generate_adversarial_examples(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    config: AttackConfig,
    device: torch.device,
    constraint_projector: Optional[Callable] = None,
) -> dict:
    """Generate adversarial examples using FGSM and PGD at multiple epsilon values.

    Args:
        constraint_projector: Optional callable(X_adv, X_orig, epsilon) -> X_adv
            that projects perturbations onto the valid feature manifold.
            When None, only standard [0,1] clamping is applied.

    Returns:
        dict with keys:
            "fgsm": {epsilon: X_adv_array, ...}
            "pgd": {epsilon: X_adv_array, ...}
            "indices": sample indices used
            "X_clean": clean samples
            "y_clean": clean labels
            "fgsm_success": {epsilon: rate, ...}
            "pgd_success": {epsilon: rate, ...}
    """
    # Subsample
    n = min(config.num_attack_samples, len(X))
    rng = np.random.RandomState(42)
    indices = rng.choice(len(X), size=n, replace=False)
    X_sub = X[indices]
    y_sub = y[indices]

    # Unwrap DataParallel
    base_model = model.module if isinstance(model, nn.DataParallel) else model
    base_model.eval()

    batch_size = config.attack_batch_size

    # Clean predictions
    with torch.no_grad():
        preds_clean = []
        for i in range(0, n, batch_size):
            batch = torch.tensor(X_sub[i : i + batch_size], dtype=torch.float32, device=device)
            preds_clean.append(base_model(batch).argmax(1).cpu().numpy())
        preds_clean = np.concatenate(preds_clean)

    results = {
        "fgsm": {},
        "pgd": {},
        "indices": indices,
        "X_clean": X_sub,
        "y_clean": y_sub,
        "preds_clean": preds_clean,
        "fgsm_success": {},
        "pgd_success": {},
    }

    # --- FGSM at each epsilon ---
    for eps in config.fgsm_epsilons:
        logger.info(f"  FGSM attack (epsilon={eps})")
        start = time.time()
        adv_batches = []
        for i in range(0, n, batch_size):
            X_batch = X_sub[i : i + batch_size]
            y_batch = y_sub[i : i + batch_size]
            X_adv = fgsm_attack(base_model, X_batch, y_batch, eps, device, constraint_projector)
            adv_batches.append(X_adv)
        X_adv_full = np.concatenate(adv_batches, axis=0)
        results["fgsm"][eps] = X_adv_full
        elapsed = time.time() - start

        # Success rate: fraction where prediction changed
        with torch.no_grad():
            preds_adv = []
            for i in range(0, n, batch_size):
                batch = torch.tensor(
                    X_adv_full[i : i + batch_size], dtype=torch.float32, device=device
                )
                preds_adv.append(base_model(batch).argmax(1).cpu().numpy())
            preds_adv = np.concatenate(preds_adv)
        success_rate = float((preds_clean != preds_adv).mean())
        results["fgsm_success"][eps] = success_rate

        # L-inf perturbation magnitude
        linf = float(np.max(np.abs(X_adv_full - X_sub)))
        logger.info(
            f"    FGSM eps={eps}: success={success_rate:.4f}, "
            f"L-inf={linf:.4f} ({elapsed:.1f}s)"
        )

    # --- PGD at each epsilon ---
    for eps in config.pgd_epsilons:
        step_size = config.pgd_step_size_factor * eps / config.pgd_num_steps
        logger.info(
            f"  PGD attack (epsilon={eps}, steps={config.pgd_num_steps}, "
            f"step_size={step_size:.5f})"
        )
        start = time.time()
        adv_batches = []
        for i in range(0, n, batch_size):
            X_batch = X_sub[i : i + batch_size]
            y_batch = y_sub[i : i + batch_size]
            X_adv = pgd_attack(
                base_model, X_batch, y_batch, eps, step_size, config.pgd_num_steps, device,
                constraint_projector,
            )
            adv_batches.append(X_adv)
        X_adv_full = np.concatenate(adv_batches, axis=0)
        results["pgd"][eps] = X_adv_full
        elapsed = time.time() - start

        with torch.no_grad():
            preds_adv = []
            for i in range(0, n, batch_size):
                batch = torch.tensor(
                    X_adv_full[i : i + batch_size], dtype=torch.float32, device=device
                )
                preds_adv.append(base_model(batch).argmax(1).cpu().numpy())
            preds_adv = np.concatenate(preds_adv)
        success_rate = float((preds_clean != preds_adv).mean())
        results["pgd_success"][eps] = success_rate

        linf = float(np.max(np.abs(X_adv_full - X_sub)))
        logger.info(
            f"    PGD eps={eps}: success={success_rate:.4f}, "
            f"L-inf={linf:.4f} ({elapsed:.1f}s)"
        )

    return results
