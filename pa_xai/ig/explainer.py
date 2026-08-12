"""Sequential-Path Integrated Gradients explainer for NIDS.

Uses a two-phase integration strategy for mixed continuous/discrete
features:

- Phase 1: Standard IG on continuous features (Gauss-Legendre
  quadrature) while discrete features are held at baseline.
- Phase 2: Exact finite difference for discrete features
  (F(input) - F(mixed)), distributed among changed features.

All intermediate points are domain-valid by construction, and the
completeness axiom is preserved.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn

from pa_xai.core.constraints import ConstraintEnforcer, impossible_indices_for
from pa_xai.core.result import ExplanationResult
from pa_xai.core.schemas import (
    DatasetSchema,
    ICMP_PROTOCOL_INT,
    TCP_PROTOCOL_INT,
    UDP_PROTOCOL_INT,
    detect_protocol_encoding,
)


class _SoftmaxModel(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.softmax(self.model(x))


def _has_rnn_modules(model: nn.Module) -> bool:
    return any(
        isinstance(m, (nn.LSTM, nn.GRU, nn.RNN))
        for m in model.modules()
    )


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


def _gauss_legendre_alphas(n_steps: int):
    nodes, weights = np.polynomial.legendre.leggauss(n_steps)
    alphas = 0.5 * (1.0 + nodes)
    step_sizes = 0.5 * weights
    return step_sizes, alphas


class ProtocolAwareIG:
    """Sequential-Path Integrated Gradients for NIDS.

    Baseline: for each output class, the training sample whose logit
    is closest to zero is precomputed at init (per the original IG
    paper's guidance on near-zero-output baselines).

    Attribution uses a two-phase sequential path:

    - **Phase 1 (continuous)**: linearly interpolate continuous
      features from baseline to input while holding discrete features
      at baseline.  Standard Gauss-Legendre IG gives exact attributions.
    - **Phase 2 (discrete)**: compute the exact output difference
      from flipping discrete features (protocol, flags, etc.) from
      baseline to input values.  No gradient needed — just
      ``F(input) - F(mixed)``, distributed among changed features.

    This avoids evaluating the model on impossible intermediate states
    (e.g. protocol_type=2.6, SYN_flag=0.4) and guarantees the
    completeness axiom: ``sum(attributions) == F(input) - F(baseline)``.
    """

    def __init__(
        self,
        schema: DatasetSchema,
        model: nn.Module,
        X_train: np.ndarray,
        multiply_by_inputs: bool = True,
        use_softmax: bool = True,
        batch_size: int = 512,
        path_mode: str = "straight",
        scaler=None,
        tcp_label_value: int | float | None = None,
        udp_label_value: int | float | None = None,
        icmp_label_value: int | float | None = None,
    ) -> None:
        self.schema = schema
        self.model = model
        self.multiply_by_inputs = multiply_by_inputs
        self.use_softmax = use_softmax
        self._forward_model: nn.Module | None = None  # cached; built once

        # "straight" is the deployed construction and the ablation reference.
        # "manifold" projects every interpolation point back onto the feasible
        # set and integrates along the ACTUAL path. The straight line between two
        # feasible endpoints preserves linear and convex constraints but not
        # derived quantities: a rate is a quotient and a length variance is a
        # square, and interpolating either independently of its operands leaves
        # the manifold. Projection repairs that; the cost is that the path is no
        # longer straight, so the attribution must accumulate the true tangent
        # and completeness becomes an empirical bound rather than an identity.
        if path_mode not in ("straight", "manifold"):
            raise ValueError(f"path_mode must be 'straight' or 'manifold', got {path_mode!r}")
        if path_mode == "manifold" and not multiply_by_inputs:
            # The projected path integrates the gradient along the actual
            # tangent, so the displacement is inside the sum and there is no
            # "gradient only" variant to return. Failing here beats silently
            # handing back displacement-weighted values to a caller who asked
            # for raw averaged gradients.
            raise ValueError(
                "path_mode='manifold' requires multiply_by_inputs=True: the "
                "line integral already carries the displacement, so a "
                "gradient-only attribution is not defined for this path."
            )
        self.path_mode = path_mode
        self._enforcer = ConstraintEnforcer(schema)

        # Optional MinMax scaler.  Rows are stored/explained in the scaler's
        # (model) space, but the protocol-impossible index set is defined on RAW
        # units, so round-trip the protocol column to raw before classifying the
        # flow's protocol (mirrors DomainConstraintFuzzer / ProtocolAwareLIME).
        self._scaler = scaler
        self._tcp_label_value = tcp_label_value
        self._udp_label_value = udp_label_value
        self._icmp_label_value = icmp_label_value
        if scaler is not None:
            self._data_min = scaler.data_min_.astype(np.float64)
            self._data_range = (scaler.data_max_ - scaler.data_min_).astype(np.float64)

        self._baselines = self._precompute_baselines(X_train, batch_size)

    def _get_device(self) -> torch.device:
        return next(self.model.parameters()).device

    @torch.no_grad()
    def _precompute_baselines(
        self, X_train: np.ndarray, batch_size: int,
    ) -> dict[int, np.ndarray]:
        """Keep the decision-boundary prototype (training sample with |logit|
        closest to zero) per class, AND per (class, protocol).

        The per-(class, protocol) table lets the reference be PROTOCOL-MATCHED
        to the explained flow: a UDP flow is explained against a UDP prototype,
        not a TCP one.  Without this, the class prototype is usually a TCP flow,
        so on a UDP flow the (impossible) TCP-flag difference from the baseline
        gets attributed.  The per-class table remains as a fallback.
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

        Mirrors ``DomainConstraintFuzzer._resolve_encoding`` so the impossible
        index set is derived identically to how the neighborhood was enforced.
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

    def _project_rows(self, rows_scaled: np.ndarray, proto_row_raw: np.ndarray) -> np.ndarray:
        """Project scaled rows onto the feasible set, returning scaled rows.

        The model and the interpolation live in the scaler's space; the
        constraints are defined on RAW units. Measuring feasibility without this
        round-trip is what produced the earlier apparent constraint failures, so
        the projection is applied in raw units and mapped back.
        """
        rows = np.asarray(rows_scaled, dtype=np.float64)
        if self._scaler is not None:
            raw = rows * self._data_range + self._data_min
        else:
            raw = rows.copy()

        encoding, tcp_val, udp_val, icmp_val = self._resolve_encoding(proto_row_raw)
        pidx = self.schema.protocol_index
        proto = float(proto_row_raw[pidx]) if pidx is not None else None

        enforced = self._enforcer.enforce(
            raw, proto, encoding,
            tcp_label_value=tcp_val, udp_label_value=udp_val, icmp_label_value=icmp_val,
        )

        if self._scaler is not None:
            safe = np.where(self._data_range == 0.0, 1.0, self._data_range)
            return (enforced - self._data_min) / safe
        return enforced

    def _manifold_continuous(self, x_tensor, baseline_tensor, target, n_steps,
                             cont_indices, disc_indices, device):
        """Integrate along the projected path, accumulating the true tangent.

        Returns ``(attributions, gamma_end)``: the per-feature line-integral
        contributions and the final point of the projected path (continuous
        features advanced, discrete still at baseline).

        The sum is a trapezoid rule over the ACTUAL displacement between
        consecutive projected points, ``sum_k mean(g_k, g_{k+1}) . (y_{k+1} -
        y_k)``. Using the straight-line displacement here instead would produce a
        quantity that is neither straight-line Integrated Gradients nor the line
        integral along this path.
        """
        forward_model = self._get_forward_model()
        d = x_tensor.shape[0]

        base_np = baseline_tensor.detach().cpu().numpy().astype(np.float64)
        x_np = x_tensor.detach().cpu().numpy().astype(np.float64)

        # Discrete features stay at the baseline through phase 1, so the protocol
        # that gates the constraints is the baseline's, which is protocol-matched.
        proto_raw = base_np * self._data_range + self._data_min if self._scaler is not None else base_np

        alphas = np.linspace(0.0, 1.0, int(n_steps) + 1)
        path = np.repeat(base_np[None, :], len(alphas), axis=0)
        path[:, cont_indices] = (
            base_np[cont_indices][None, :]
            + alphas[:, None] * (x_np[cont_indices] - base_np[cont_indices])[None, :]
        )
        gamma = self._project_rows(path, proto_raw)

        gamma_t = torch.tensor(gamma, dtype=torch.float32, device=device, requires_grad=True)
        outputs = forward_model(gamma_t)
        grads = torch.autograd.grad(outputs[:, target].sum(), gamma_t)[0]
        g = grads.detach().cpu().numpy().astype(np.float64)

        seg = gamma[1:] - gamma[:-1]              # actual displacement per segment
        gmid = 0.5 * (g[1:] + g[:-1])             # trapezoid weights
        contrib = (gmid * seg).sum(axis=0)

        attributions = torch.zeros(d, dtype=torch.float32, device=device)
        keep = np.zeros(d, dtype=bool)
        keep[cont_indices] = True
        # Contributions are taken on the continuous coordinates. That is only
        # complete while the projection leaves DISCRETE coordinates alone, which
        # holds on the shipped schemas (no discrete co-occurrence consequent, and
        # the discrete derived targets are equalities of operands phase 1 pins at
        # baseline) but is a schema property, not a law. Assert it rather than
        # let a future schema drop line-integral mass in silence.
        if disc_indices:
            moved_disc = np.abs(gamma[1:, disc_indices] - gamma[:-1, disc_indices]).max()
            if moved_disc > 0.0:
                raise RuntimeError(
                    "the projection moved a discrete coordinate by "
                    f"{moved_disc:.3g}; its line-integral contribution would be "
                    "discarded. Extend the accumulation to the moved coordinates "
                    "before using this schema."
                )
        attributions[torch.tensor(np.where(keep)[0], dtype=torch.long, device=device)] = (
            torch.tensor(contrib[keep], dtype=torch.float32, device=device)
        )
        gamma_end = torch.tensor(gamma[-1], dtype=torch.float32, device=device)
        return attributions, gamma_end

    def path_points(self, x_row: np.ndarray, target: int, n_steps: int) -> np.ndarray:
        """The evaluation points this explainer would integrate over, in RAW units.

        Exposed so that a validity measurement scores the path that is actually
        deployed rather than a reconstruction of it. A reconstruction drifts from
        the implementation and then reports a property the deployed code does not
        have.
        """
        baseline = self._select_baseline(np.asarray(x_row, dtype=np.float64), target)
        base_np = np.asarray(baseline, dtype=np.float64)
        x_np = np.asarray(x_row, dtype=np.float64)
        disc = set(self.schema.discrete_indices)
        cont = [i for i in range(len(x_np)) if i not in disc]

        # Each mode reports the nodes it actually integrates over. The straight
        # branch evaluates at Gauss-Legendre quadrature nodes, which exclude both
        # endpoints; sampling the segment uniformly instead would include the
        # real anchor flow at alpha=0 and count it as a valid evaluation point
        # the method never makes.
        if self.path_mode == "manifold":
            alphas = np.linspace(0.0, 1.0, int(n_steps) + 1)
        else:
            _, alphas = _gauss_legendre_alphas(int(n_steps))
            alphas = np.asarray(alphas, dtype=np.float64)

        path = np.repeat(base_np[None, :], len(alphas), axis=0)
        if cont:
            path[:, cont] = (
                base_np[cont][None, :]
                + alphas[:, None] * (x_np[cont] - base_np[cont])[None, :]
            )

        if self.path_mode == "manifold":
            proto_raw = (
                base_np * self._data_range + self._data_min
                if self._scaler is not None else base_np
            )
            path = self._project_rows(path, proto_raw)

        if self._scaler is not None:
            return path * self._data_range + self._data_min
        return path

    def _select_baseline(self, x_row: np.ndarray, target: int) -> np.ndarray:
        """Protocol-matched decision-boundary baseline for ``x_row``.

        Falls back to the per-class prototype when no same-protocol benign
        prototype exists (rare protocols) or when the schema has no protocol.

        HARDENING (full-PA guarantee): after selecting the baseline, force it to
        agree with the instance on every protocol-impossible index
        (``baseline[imp] = x_row[imp]``).  This makes ``(x - baseline) == 0`` on
        those features for EVERY baseline — including the per-class fallback,
        which can be a TCP flow and would otherwise leak nonzero attribution onto
        TCP-only features of a non-TCP flow.  For a protocol-matched hit this is a
        numerical no-op (both are real flows of the same protocol, already equal
        on the mandated coords); it converts "~0 in practice" into "0 by
        construction" for IG (attribution ∝ (x - baseline)).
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

    def _get_forward_model(self) -> nn.Module:
        # Built once and cached: previously every explain call deep-copied the
        # whole model (per-sample setup cost). The wrapper never mutates weights,
        # so one shared eval-mode clone is reused across all samples/threads.
        if self._forward_model is None:
            device = self._get_device()
            model_clone = copy.deepcopy(self.model).to(device)
            m = _SoftmaxModel(model_clone) if self.use_softmax else model_clone
            m.eval()
            self._forward_model = m
        return self._forward_model

    def _compute_ig(self, x_tensor, baseline_tensor, x_row, target, n_steps):
        """Compute IG using Sequential Path to guarantee completeness.

        Phase 1 — Continuous integration: interpolate continuous features
        from baseline to input while holding discrete features at baseline.
        Standard Gauss-Legendre quadrature gives exact IG attributions for
        continuous features.

        Phase 2 — Discrete finite difference: with continuous features now
        at input values, compute the exact output change from flipping
        discrete features from baseline to input.  This is distributed
        equally among the discrete features that changed (no gradient
        needed — it's a direct F(after) - F(before)).

        Because continuous attribution uses proper IG and discrete
        attribution uses exact finite difference, the completeness
        axiom holds: sum(attributions) == F(input) - F(baseline).
        """
        device = self._get_device()
        step_sizes, alphas = _gauss_legendre_alphas(n_steps)
        forward_model = self._get_forward_model()

        attributions = torch.zeros_like(x_tensor)
        disc_indices = self.schema.discrete_indices
        cont_indices = [i for i in range(len(x_row)) if i not in disc_indices]

        # ==================================================
        # Phase 1: Continuous IG (discrete held at baseline)
        # ==================================================
        gamma_end = None
        if cont_indices and self.path_mode == "manifold":
            attributions, gamma_end = self._manifold_continuous(
                x_tensor, baseline_tensor, target, n_steps,
                cont_indices, disc_indices, device,
            )
        elif cont_indices:
            path = baseline_tensor.unsqueeze(0).repeat(n_steps, 1)
            alphas_t = torch.tensor(alphas, dtype=torch.float32, device=device).unsqueeze(1)
            path[:, cont_indices] = (
                baseline_tensor[cont_indices]
                + alphas_t * (x_tensor[cont_indices] - baseline_tensor[cont_indices])
            )

            # Single batched forward+backward over all quadrature nodes instead
            # of n_steps sequential batch-size-1 passes. The rows are independent,
            # so d(sum_i out_i)/d(path)[i] == d(out_i)/d(path_i) — exactly the
            # per-step gradient the loop computed, at a fraction of the launches.
            path.requires_grad_(True)
            outputs = forward_model(path)
            grads = torch.autograd.grad(outputs[:, target].sum(), path)[0]
            step_sizes_t = torch.tensor(
                step_sizes, dtype=torch.float32, device=device,
            ).unsqueeze(1)
            total_grads = (grads * step_sizes_t).sum(dim=0)

            if self.multiply_by_inputs:
                attributions[cont_indices] = (
                    total_grads[cont_indices]
                    * (x_tensor[cont_indices] - baseline_tensor[cont_indices])
                )
            else:
                attributions[cont_indices] = total_grads[cont_indices]

        # ==================================================
        # Phase 2: Discrete finite difference
        # ==================================================
        # x_mixed = continuous at input, discrete at baseline
        if gamma_end is not None:
            # The projected path ends at gamma(1), which need not equal the input:
            # an input that is itself slightly off the feasible set is pulled onto
            # it. The discrete flip is therefore measured between the two feasible
            # points, and the leftover F(input) - F(feasible input) is reported in
            # the convergence delta rather than being spread over features it
            # cannot be attributed to.
            x_mixed = gamma_end
            x_end = gamma_end.clone()
            if disc_indices:
                x_end[disc_indices] = x_tensor[disc_indices]
            # Project x_end under the INPUT's protocol, not the baseline's. The
            # enforcer pins the protocol column to whatever value it is handed,
            # so passing the baseline's would silently undo the discrete flip
            # this point exists to measure and gate the protocol-only zeroing by
            # the wrong protocol. Identical in the protocol-matched case; it is
            # the per-class fallback baseline that makes them differ.
            x_np = x_tensor.detach().cpu().numpy().astype(np.float64)
            proto_raw = (
                x_np * self._data_range + self._data_min
                if self._scaler is not None else x_np
            )
            x_end = torch.tensor(
                self._project_rows(
                    x_end.detach().cpu().numpy()[None, :].astype(np.float64), proto_raw,
                )[0],
                dtype=torch.float32, device=device,
            )
        else:
            x_mixed = x_tensor.clone()
            if disc_indices:
                x_mixed[disc_indices] = baseline_tensor[disc_indices]
            x_end = x_tensor

        # One batched forward over [baseline, mixed, feasible end, input].
        with torch.no_grad():
            quad = torch.stack([baseline_tensor, x_mixed, x_end, x_tensor], dim=0)
            F_vals = forward_model(quad)[:, target]
            F_baseline = float(F_vals[0].item())
            F_mixed = float(F_vals[1].item())
            F_end = float(F_vals[2].item())
            F_input = float(F_vals[3].item())

        if disc_indices:
            discrete_diff = F_end - F_mixed
            # Compare in the dtype the model actually sees (float32 x_tensor), not the
            # caller's x_row: a mixed-dtype x_row (float64) vs float32 baseline comparison
            # can phantom-flag a mandated I_P coordinate whose value is not float32-exact,
            # giving it a nonzero Phase-2 attribution. Comparing float32-vs-float32 keeps the
            # exact-zero-on-I_P guarantee unconditional (bit-identical on deployed float32
            # inputs, where x_tensor[idx] == x_row[idx]).
            changed = [
                idx for idx in disc_indices
                if x_tensor[idx].item() != baseline_tensor[idx].item()
            ]
            if changed:
                per_feature = discrete_diff / len(changed)
                for idx in changed:
                    attributions[idx] = per_feature

        # ==================================================
        # Convergence check
        # ==================================================
        attr_np = attributions.detach().cpu().numpy()
        delta = float(attr_np.sum()) - (F_input - F_baseline)

        return attr_np, delta

    def explain_instance(
        self,
        x_row: np.ndarray,
        target: int | None = None,
        n_steps: int = 50,
        return_convergence_delta: bool = False,
    ) -> ExplanationResult:
        device = self._get_device()
        x_tensor = torch.tensor(x_row, dtype=torch.float32, device=device)

        if target is None:
            self.model.eval()
            with torch.no_grad():
                logits = self.model(x_tensor.unsqueeze(0))
                target = int(torch.argmax(logits, dim=1).item())

        baseline = self._select_baseline(x_row, target)
        baseline_tensor = torch.tensor(baseline, dtype=torch.float32, device=device)

        with _disable_cudnn_for_rnn(self.model):
            attributions, convergence_delta = self._compute_ig(
                x_tensor, baseline_tensor, x_row, target, n_steps,
            )

        return ExplanationResult(
            feature_names=list(self.schema.feature_names),
            attributions=attributions,
            method="pa_ig",
            predicted_class=target,
            num_samples=None,
            convergence_delta=convergence_delta if return_convergence_delta else None,
            baseline_used=baseline,
        )

    def explain_pcap(
        self,
        pcap_path: str,
        feature_fn,
        feature_names: list[str],
        mode: str = "packet",
        target: int | None = None,
        n_steps: int = 50,
    ) -> ExplanationResult:
        """Generate an IG explanation from a PCAP file."""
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

        return self.explain_instance(x_row, target=target, n_steps=n_steps)
