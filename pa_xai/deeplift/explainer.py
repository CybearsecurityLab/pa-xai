"""DeepLIFT explainer for NIDS with min-logit baseline selection."""

from __future__ import annotations

import copy
import threading
import warnings
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn

from pa_xai.core.constraints import impossible_indices_for
from pa_xai.core.result import ExplanationResult
from pa_xai.core.schemas import (
    DatasetSchema,
    ICMP_PROTOCOL_INT,
    TCP_PROTOCOL_INT,
    UDP_PROTOCOL_INT,
    detect_protocol_encoding,
)


_DEEPLIFT_SUPPORTED = (
    nn.ReLU, nn.ELU, nn.LeakyReLU, nn.Sigmoid, nn.Tanh, nn.Softplus,
    nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d, nn.Softmax,
)

_DEEPLIFT_UNSUPPORTED_COMMON = (nn.GELU, nn.SiLU, nn.Mish)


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


class ProtocolAwareDeepLIFT:
    """DeepLIFT for NIDS with min-logit baseline selection.

    Baseline: for each output class, the training sample whose logit
    is closest to zero is precomputed at init (per the original
    DeepLIFT paper's guidance on near-zero-output baselines).  This
    is deterministic and requires no per-explanation forward passes.

    DeepLIFT evaluates only two points (baseline and input), so no
    path interpolation or constraint enforcement is needed.
    """

    def __init__(
        self,
        schema: DatasetSchema,
        model: nn.Module,
        X_train: np.ndarray,
        multiply_by_inputs: bool = True,
        eps: float = 1e-10,
        batch_size: int = 512,
        scaler=None,
        tcp_label_value: int | float | None = None,
        udp_label_value: int | float | None = None,
        icmp_label_value: int | float | None = None,
    ) -> None:
        self.schema = schema
        self.model = model
        unsupported = [
            type(m).__name__ for m in model.modules()
            if isinstance(m, _DEEPLIFT_UNSUPPORTED_COMMON)
        ]
        if unsupported:
            warnings.warn(
                f"Model contains activations unsupported by DeepLIFT's rescale rule: "
                f"{unsupported}. These layers will use standard gradients instead.",
                stacklevel=2,
            )
        self.multiply_by_inputs = multiply_by_inputs
        self.eps = eps
        # Optional MinMax scaler.  The protocol-impossible index set is defined on
        # RAW units, so round-trip the protocol column to raw before classifying
        # the flow's protocol (mirrors DomainConstraintFuzzer / ProtocolAwareLIME).
        self._scaler = scaler
        self._tcp_label_value = tcp_label_value
        self._udp_label_value = udp_label_value
        self._icmp_label_value = icmp_label_value
        if scaler is not None:
            self._data_min = scaler.data_min_.astype(np.float64)
            self._data_range = (scaler.data_max_ - scaler.data_min_).astype(np.float64)
        # Thread-local DeepLift (+ its model clone). captum registers/removes
        # hooks on the model inside attribute(), so a single clone shared across
        # the harness's worker threads would race; a per-thread clone is built
        # once and reused, removing the per-call copy.deepcopy(model).
        self._local = threading.local()

        # Precompute one baseline per output class: the training sample
        # whose logit for that class is closest to zero.
        self._baselines = self._precompute_baselines(X_train, batch_size)

    def _get_device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _get_deeplift(self):
        """Get or build this thread's cached DeepLift (one clone per thread)."""
        dl = getattr(self._local, "dl", None)
        if dl is None:
            from captum.attr import DeepLift
            device = self._get_device()
            softmax_model = _SoftmaxModel(copy.deepcopy(self.model).to(device))
            softmax_model.eval()
            dl = DeepLift(
                softmax_model, eps=self.eps,
                multiply_by_inputs=self.multiply_by_inputs,
            )
            self._local.dl = dl
        return dl

    @torch.no_grad()
    def _precompute_baselines(
        self, X_train: np.ndarray, batch_size: int,
    ) -> dict[int, np.ndarray]:
        """Keep the decision-boundary prototype (min |logit|) per class AND per
        (class, protocol), so the reference can be PROTOCOL-MATCHED to the
        explained flow (a UDP flow against a UDP prototype, not a TCP one).
        """
        device = self._get_device()
        self.model.eval()
        pidx = self.schema.protocol_index

        n = len(X_train)
        best: dict[int, tuple[float, np.ndarray]] = {}
        best_cp: dict[tuple[int, float], tuple[float, np.ndarray]] = {}

        for start in range(0, n, batch_size):
            batch_np = X_train[start : start + batch_size]
            batch_t = torch.tensor(batch_np, dtype=torch.float32, device=device)
            abs_logits = self.model(batch_t).abs().cpu().numpy()
            protos = batch_np[:, pidx] if pidx is not None else None

            num_classes = abs_logits.shape[1]
            for c in range(num_classes):
                col = abs_logits[:, c]
                i = int(col.argmin())
                if c not in best or float(col[i]) < best[c][0]:
                    best[c] = (float(col[i]), batch_np[i].copy())
                if protos is not None:
                    for p in np.unique(protos):
                        cand = np.where(protos == p)[0]
                        j = int(cand[int(col[cand].argmin())])
                        key = (c, float(p))
                        if key not in best_cp or float(col[j]) < best_cp[key][0]:
                            best_cp[key] = (float(col[j]), batch_np[j].copy())

        self._baselines_cp = {k: s for k, (_, s) in best_cp.items()}
        return {c: sample for c, (_, sample) in best.items()}

    def _resolve_encoding(self, x_row: np.ndarray):
        """Resolve protocol encoding and TCP/UDP/ICMP label values (raw units).

        Mirrors ``DomainConstraintFuzzer._resolve_encoding``.
        """
        encoding = self.schema.protocol_encoding
        tcp_val = TCP_PROTOCOL_INT
        udp_val = UDP_PROTOCOL_INT
        icmp_val = ICMP_PROTOCOL_INT
        if self.schema.protocol_index is not None:
            if encoding == "auto":
                encoding = detect_protocol_encoding(
                    x_row, self.schema.protocol_feature, self.schema.feature_names,
                )
            if encoding == "string":
                if self._tcp_label_value is not None:
                    tcp_val = self._tcp_label_value
                if self._udp_label_value is not None:
                    udp_val = self._udp_label_value
                if self._icmp_label_value is not None:
                    icmp_val = self._icmp_label_value
        return encoding, tcp_val, udp_val, icmp_val

    def _impossible_indices(self, x_row: np.ndarray) -> np.ndarray:
        """Protocol-impossible feature indices for ``x_row`` (RAW-unit protocol)."""
        s = self.schema
        if s.protocol_index is None:
            return np.empty(0, dtype=np.intp)
        raw_row = x_row
        if self._scaler is not None:
            raw_row = np.asarray(x_row, dtype=np.float64) * self._data_range + self._data_min
        encoding, tcp_val, udp_val, icmp_val = self._resolve_encoding(raw_row)
        raw_proto = float(raw_row[s.protocol_index])
        return impossible_indices_for(s, raw_proto, encoding, tcp_val, udp_val, icmp_val)

    def _select_baseline(self, x_row: np.ndarray, target: int) -> np.ndarray:
        """Protocol-matched decision-boundary baseline; per-class fallback.

        HARDENING (full-PA guarantee): force the selected baseline to agree with
        the instance on every protocol-impossible index
        (``baseline[imp] = x_row[imp]``), so ``(x - baseline) == 0`` on those
        features for EVERY baseline — including the per-class fallback (often a
        TCP flow), which would otherwise leak nonzero attribution onto TCP-only
        features of a non-TCP flow.  DeepLIFT attribution is
        ``multiplier * (x - baseline)``, so this guarantees exact 0 there.  A
        numerical no-op on protocol-matched hits.
        """
        pidx = self.schema.protocol_index
        cp = getattr(self, "_baselines_cp", None)
        baseline = None
        if pidx is not None and cp:
            baseline = cp.get((int(target), float(x_row[pidx])))
        if baseline is None:
            baseline = self._baselines[target]

        imp = self._impossible_indices(x_row)
        if imp.size:
            baseline = baseline.copy()
            baseline[imp] = np.asarray(x_row, dtype=baseline.dtype)[imp]
        return baseline

    def explain_instance(
        self,
        x_row: np.ndarray,
        target: int | None = None,
        return_convergence_delta: bool = False,
    ) -> ExplanationResult:
        device = self._get_device()
        x_tensor = torch.tensor(x_row, dtype=torch.float32, device=device).unsqueeze(0)

        if target is None:
            self.model.eval()
            with torch.no_grad():
                logits = self.model(x_tensor)
                target = int(torch.argmax(logits, dim=1).item())

        baseline = self._select_baseline(x_row, target)
        baseline_tensor = torch.tensor(baseline, dtype=torch.float32, device=device).unsqueeze(0).requires_grad_(True)

        dl = self._get_deeplift()

        convergence_delta = None
        with warnings.catch_warnings(), _disable_cudnn_for_rnn(self.model):
            warnings.filterwarnings("ignore", message="Setting forward, backward hooks")
            x_input = x_tensor.requires_grad_(True)
            result = dl.attribute(
                x_input,
                baselines=baseline_tensor,
                target=target,
                return_convergence_delta=return_convergence_delta,
            )
            if return_convergence_delta:
                attrs, delta = result
                convergence_delta = float(delta.item())
            else:
                attrs = result

        attributions = attrs.detach().cpu().numpy().flatten()

        return ExplanationResult(
            feature_names=list(self.schema.feature_names),
            attributions=attributions,
            method="pa_deeplift",
            predicted_class=target,
            num_samples=None,
            convergence_delta=convergence_delta,
            baseline_used=baseline,
        )

    def explain_pcap(
        self,
        pcap_path: str,
        feature_fn,
        feature_names: list[str],
        mode: str = "packet",
        target: int | None = None,
        return_convergence_delta: bool = False,
    ) -> ExplanationResult:
        """Generate a DeepLIFT explanation from a PCAP file."""
        from pa_xai.pcap.pipeline import PcapPipeline

        pipeline = PcapPipeline()
        if mode == "packet":
            packets = pipeline.parser.parse_packets(pcap_path)
            if not packets:
                raise ValueError("No packets found in PCAP")
            x_row = feature_fn(packets[0])
        else:
            flows = pipeline.parser.parse_flows(pcap_path)
            if not flows:
                raise ValueError("No flows found in PCAP")
            x_row = feature_fn(flows[0])

        return self.explain_instance(x_row, target=target, return_convergence_delta=return_convergence_delta)
