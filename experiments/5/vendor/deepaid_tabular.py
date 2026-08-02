"""Faithful reimplementation of DeepAID's Tabular interpreter reference-search.

DeepAID (Han et al., CCS'21, arXiv:2109.11495; repo github.com/dongtsi/DeepAID, dormant
since Dec 2021, pins torch 1.7.1).  The upstream ``deepaid/interpreters/tabular.py``
``TabularAID.forward`` is ~40 lines of SGD-on-input over a frozen anomaly-detector, but
its package pulls a torch-1.7 ``Interpreter`` base class + matplotlib/prettytable.  Rather
than revive the dormant env, this module reimplements ``forward`` line-for-line under our
cu128 torch 2.11 (spec §2.6 permits: "implement the reference-search faithfully from its
algorithm and note it").  Verified against the upstream source retrieved 2026-08-02.

The interpreted detector ``model(x)`` must return a RECONSTRUCTION of x (the anomaly score
is hard-coded inside as reconstruction MSE — this is why DeepAID needs a benign-only
autoencoder, provided here as :class:`BenignAutoEncoder`).

Faithfulness notes vs upstream ``forward``:
  * Objective  L = ReLU(MSE(model(w), bounded_w) - (thres^2 - eps)) + lbd*||bounded_w-x||_2
  * Box bounds via clipping (``bounded_w = clip(w, MIN, MAX)``); MIN/MAX default to the
    authors' [0,1] here (upstream default is unbounded -inf/inf — noted, run as extra).
  * Interim per-step feature-preservation clip uses importance = w.grad * w.data, keeping
    only the top ``k//2`` moved coords each step (upstream line: clip_index[:-(k//2)]).
  * Final interpretation: top-k coords of (reference - anomaly)^2; returns
    {'index_inc', 'value_inc'} exactly as upstream.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class BenignAutoEncoder(nn.Module):
    """Small symmetric MLP autoencoder; ``forward(x)`` returns the reconstruction.

    Trained on benign flows only so reconstruction error is the DeepAID anomaly score.
    """

    def __init__(self, input_size: int, hidden=(64, 32), bottleneck: int = 16):
        super().__init__()
        enc_dims = [input_size, *hidden, bottleneck]
        enc = []
        for a, b in zip(enc_dims[:-1], enc_dims[1:]):
            enc += [nn.Linear(a, b), nn.ReLU()]
        self.encoder = nn.Sequential(*enc[:-1])  # drop trailing ReLU on the code
        dec_dims = [bottleneck, *reversed(hidden), input_size]
        dec = []
        for a, b in zip(dec_dims[:-1], dec_dims[1:]):
            dec += [nn.Linear(a, b), nn.ReLU()]
        self.decoder = nn.Sequential(*dec[:-1])  # linear output (features are MinMax-scaled)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def train_benign_ae(
    X_benign_train: np.ndarray,
    X_benign_val: np.ndarray,
    input_size: int,
    hidden=(64, 32),
    bottleneck: int = 16,
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 1e-3,
    threshold_pct: float = 95.0,
    device: str = "cpu",
    seed: int = 0,
) -> tuple[BenignAutoEncoder, float, dict]:
    """Train a benign-only AE; return (model, thres, info).

    ``thres`` = ``threshold_pct``-ile of per-flow reconstruction ERROR on the benign val
    split, in RMSE units (``sqrt(mean squared error)`` over the ``d`` features).

    UNITS (B1 fix): the interpreter's objective compares ``dist = MSELoss(model(w), w)``
    against ``thres**2 - eps``, and ``nn.MSELoss`` reduces by MEAN over all ``d`` elements.
    ``thres`` must therefore be on the RMSE scale (``thres**2 ~= mean squared error``).  A
    previous version used the L2-SUM error (``sqrt(sum squared error)``), which is ``sqrt(d)``
    too large: ``thres**2`` then exceeds any per-flow MSE, ``loss1`` is inactive from step 0,
    the reference search early-stops after ~2 steps, and ``x* == x`` exactly (a null search).
    The AE-flagging statistic in the adapter uses the SAME per-flow RMSE for consistency.
    """
    torch.manual_seed(seed)
    dev = torch.device(device)
    model = BenignAutoEncoder(input_size, hidden, bottleneck).to(dev)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    Xtr = torch.tensor(np.asarray(X_benign_train, dtype=np.float32))
    n = len(Xtr)
    model.train()
    for _ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            b = Xtr[perm[i : i + batch_size]].to(dev)
            opt.zero_grad()
            loss = loss_fn(model(b), b)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        Xv = torch.tensor(np.asarray(X_benign_val, dtype=np.float32)).to(dev)
        recon = model(Xv)
        # per-flow RMSE reconstruction error (sqrt of MEAN squared error over d features),
        # matching the interpreter's nn.MSELoss (mean reduction) so thres**2 ~= MSE.
        err = torch.sqrt(((recon - Xv) ** 2).mean(dim=1)).cpu().numpy()
    thres = float(np.percentile(err, threshold_pct))
    info = {
        "n_benign_train": int(n),
        "n_benign_val": int(len(X_benign_val)),
        "val_err_mean": float(err.mean()),
        "val_err_p95": float(np.percentile(err, 95.0)),
        "thres": thres,
        "threshold_pct": threshold_pct,
        "thres_units": "rmse (sqrt mean squared error; matches interpreter MSELoss)",
    }
    return model, thres, info


class TabularReferenceSearch:
    """DeepAID Tabular reference-search (faithful reimplementation of TabularAID.forward)."""

    def __init__(
        self,
        model: nn.Module,
        thres: float,
        input_size: int,
        steps: int = 500,
        lr: float = 1.0,
        k: int = 5,
        eps: float = 0.01,
        lbd: float = 0.001,
        device: str = "cpu",
        early_stop: bool = True,
    ):
        self.model = model.eval()
        self.thres = float(thres)
        self.input_size = int(input_size)
        self.steps = int(steps)
        self.lr = float(lr)
        self.k = int(k)
        self.eps = float(eps)
        self.lbd = float(lbd)
        self.device = torch.device(device)
        self.early_stop = early_stop

    def forward(self, anomaly: np.ndarray, MIN=0.0, MAX=1.0, tap=None) -> dict:
        """Search for a reference the detector deems normal near ``anomaly``.

        Returns {'index_inc', 'value_inc', 'reference', 'anomaly', 'dense_diff', 'steps',
        'time_s'}.  ``dense_diff`` = |reference - anomaly| (full vector, pre top-K).
        If ``tap`` is given, every optimizer-visited point is logged for query-validity.
        """
        anomaly_t = torch.from_numpy(np.asarray(anomaly, dtype=np.float32)).to(self.device)
        w = anomaly_t.clone().detach()
        w.requires_grad = True
        optimizer = optim.SGD([w], lr=self.lr)
        Dist = nn.MSELoss()
        Bound = nn.ReLU()
        MIN_t = torch.ones_like(w) * MIN
        MAX_t = torch.ones_like(w) * MAX

        last_loss = np.inf
        t0 = time.time()
        step = 0
        for step in range(self.steps):
            bounded_w = torch.min(torch.max(w, MIN_t), MAX_t)
            if tap is not None:
                tap.log_path_points(bounded_w.detach().cpu().numpy()[None, :])
            dist = Dist(self.model(w), bounded_w)
            loss1 = Bound(dist - (self.thres ** 2 - self.eps))
            loss2 = torch.norm(bounded_w - anomaly_t, p=2)
            loss = loss1 + self.lbd * loss2

            reserved_w = anomaly_t if step == 0 else w.clone().detach()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # interim feature-preservation clip: keep only the top k//2 moved coords
            importance = w.grad * w.data
            clip_index = torch.argsort(importance)
            clip_index = clip_index[: -(self.k // 2)] if self.k // 2 > 0 else clip_index
            with torch.no_grad():
                w.data[clip_index] = reserved_w[clip_index]

            if last_loss - loss < 1e-4 and self.early_stop:
                break
            last_loss = loss

        time_s = time.time() - t0
        anomaly_np = anomaly_t.detach().cpu().numpy()
        reference = w.detach().cpu().numpy()
        dense_diff = np.abs(reference - anomaly_np)
        imp = (reference - anomaly_np) ** 2
        idx_inc = np.argsort(imp)[-self.k :]
        return {
            "index_inc": idx_inc,
            "value_inc": reference[idx_inc],
            "reference": reference,
            "anomaly": anomaly_np,
            "dense_diff": dense_diff,
            "steps": step + 1,
            "time_s": time_s,
        }
