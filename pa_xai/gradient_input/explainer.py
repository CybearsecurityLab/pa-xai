"""Gradient x Input attribution (standard) and its protocol-aware variant.

Gradient x Input is a fast, single-backward-pass attribution:

    attribution(x)[j] = (x[j] - baseline[j]) * d f_c(x) / d x[j]

Standard Gradient x Input uses a zero reference (``baseline = 0``), i.e.
``attribution = x (.) grad``.  The **protocol-aware** variant replaces that
arbitrary (and off-manifold) zero reference with a *protocol-valid decision-
boundary prototype*: the per-class training sample whose logit is closest to
zero — exactly the baseline :class:`pa_xai.ig.ProtocolAwareIG` integrates from.
Reusing that baseline keeps PA-Grad x Input consistent with PA-IG and grounds
the attribution's reference in a real, protocol-consistent traffic record.

These are gradient methods, so they apply to differentiable (neural) models
only; tree models (RF/XGB) have no input gradient.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn

from pa_xai.core.result import ExplanationResult
from pa_xai.core.schemas import DatasetSchema


class _SoftmaxModel(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.softmax(self.model(x))


def _has_rnn_modules(model: nn.Module) -> bool:
    return any(isinstance(m, (nn.LSTM, nn.GRU, nn.RNN)) for m in model.modules())


@contextmanager
def _disable_cudnn_for_rnn(model):
    has_rnn = _has_rnn_modules(model)
    if has_rnn:
        prev = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False
    try:
        yield
    finally:
        if has_rnn:
            torch.backends.cudnn.enabled = prev


def _gradients(
    forward_model: nn.Module,
    X: np.ndarray,
    targets: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Input gradients of the per-row target output, shape ``(N, D)``."""
    grads_all = []
    for start in range(0, len(X), batch_size):
        chunk = X[start:start + batch_size]
        t = torch.tensor(chunk, dtype=torch.float32, device=device).requires_grad_(True)
        out = forward_model(t)
        tgt = torch.tensor(targets[start:start + batch_size], dtype=torch.long, device=device)
        selected = out.gather(1, tgt.unsqueeze(1)).sum()
        grads = torch.autograd.grad(selected, t)[0]
        grads_all.append(grads.detach().cpu().numpy())
    return np.concatenate(grads_all, axis=0)


class GradientInputExplainer:
    """Standard Gradient x Input for a differentiable model.

    Args:
        model: A logit-outputting ``nn.Module``.
        use_softmax: Attribute the softmax probability (default) rather than
            the raw logit, matching the IG/DeepLIFT configuration in the eval.
        batch_size: Rows per forward/backward pass.
    """

    def __init__(
        self,
        model: nn.Module,
        use_softmax: bool = True,
        batch_size: int = 8192,
    ) -> None:
        base = model.module if isinstance(model, nn.DataParallel) else model
        base.eval()
        self.model = base
        self.forward_model = _SoftmaxModel(base) if use_softmax else base
        self.forward_model.eval()
        self.batch_size = batch_size

    def _device(self) -> torch.device:
        return next(self.model.parameters()).device

    def explain_batch(self, X: np.ndarray, targets: np.ndarray | None = None) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        device = self._device()
        if targets is None:
            with torch.no_grad():
                logits = self.model(torch.tensor(X, dtype=torch.float32, device=device))
                targets = torch.argmax(logits, dim=1).cpu().numpy()
        with _disable_cudnn_for_rnn(self.model):
            grads = _gradients(self.forward_model, X, targets, device, self.batch_size)
        return (X * grads).astype(np.float32)


class ProtocolAwareGradientInput:
    """Protocol-aware Gradient x Input.

    Uses the same per-class near-zero-logit decision-boundary prototype as
    :class:`pa_xai.ig.ProtocolAwareIG` as the attribution reference, so

        attribution(x)[j] = (x[j] - baseline_c[j]) * d f_c(x) / d x[j]

    with ``baseline_c`` a protocol-valid training record for the predicted
    class ``c``.  The PA-IG baseline table is reused directly (no recompute of
    the constraint logic — this composes with the recalibrated projector via
    PA-IG).
    """

    def __init__(
        self,
        schema: DatasetSchema,
        model: nn.Module,
        X_train: np.ndarray,
        use_softmax: bool = True,
        batch_size: int = 8192,
        scaler=None,
        tcp_label_value: int | float | None = None,
        udp_label_value: int | float | None = None,
        icmp_label_value: int | float | None = None,
    ) -> None:
        from pa_xai.ig import ProtocolAwareIG

        base = model.module if isinstance(model, nn.DataParallel) else model
        base.eval()
        self.schema = schema
        self.model = base
        self.forward_model = _SoftmaxModel(base) if use_softmax else base
        self.forward_model.eval()
        self.batch_size = batch_size
        # Reuse PA-IG's protocol-valid, per-class decision-boundary baselines AND
        # its full-PA baseline hardening (baseline == instance on impossible
        # coords), so PA-GradInput == (x - baseline) * grad is exact 0 there too.
        self._ig = ProtocolAwareIG(
            schema, base, X_train, use_softmax=use_softmax,
            scaler=scaler, tcp_label_value=tcp_label_value,
            udp_label_value=udp_label_value, icmp_label_value=icmp_label_value,
        )
        self._baselines = self._ig._baselines

    def _device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _baseline_matrix(self, X: np.ndarray, targets: np.ndarray, d: int) -> np.ndarray:
        # Protocol-match the reference per row via PA-IG's selector (a UDP flow
        # gets a UDP prototype), falling back to the per-class prototype.
        mat = np.zeros((len(targets), d), dtype=np.float32)
        for i, t in enumerate(targets):
            base = self._ig._select_baseline(X[i], int(t))
            if base is not None:
                mat[i] = base
        return mat

    def explain_batch(self, X: np.ndarray, targets: np.ndarray | None = None) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        device = self._device()
        if targets is None:
            with torch.no_grad():
                logits = self.model(torch.tensor(X, dtype=torch.float32, device=device))
                targets = torch.argmax(logits, dim=1).cpu().numpy()
        baseline = self._baseline_matrix(X, targets, X.shape[1])
        with _disable_cudnn_for_rnn(self.model):
            grads = _gradients(self.forward_model, X, targets, device, self.batch_size)
        return ((X - baseline) * grads).astype(np.float32)

    def explain_instance(self, x_row: np.ndarray) -> ExplanationResult:
        x = np.asarray(x_row, dtype=np.float32)[None, :]
        device = self._device()
        with torch.no_grad():
            target = int(torch.argmax(self.model(torch.tensor(x, device=device)), dim=1).item())
        attrs = self.explain_batch(x, np.array([target]))[0]
        return ExplanationResult(
            feature_names=list(self.schema.feature_names),
            attributions=attrs,
            method="pa_gradient_input",
            predicted_class=target,
            num_samples=None,
            baseline_used=self._baselines.get(target),
        )
