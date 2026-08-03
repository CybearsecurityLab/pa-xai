"""Gradient-method analog of the protocol-valid-region figure (fig:gradient_path).

Gradient attribution never perturbs the input; it evaluates the model along a
straight-line path from a REFERENCE. This figure shows that the standard
all-zeros reference is not a network flow and every integration point inherits
fractional protocol state, whereas the protocol-aware reference is a real flow
and the path stays realizable.

Panel (a): continuous length plane (payload vs IP total length). Valid line
y = H + x. Standard IG integrates origin -> input; every point is off the line
by H(1-alpha). PA-IG integrates a real prototype -> input, staying on the line.
Panel (b): discrete TCP flag byte. Standard IG sweeps fractional flag values
alpha*f; PA holds the flag byte at a real state and steps it exactly (2 points).

Reuses helpers from plot_protocol_valid_region.py. Outputs:
docs/paper/figures/gradient_path_region.{pdf,png}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from plot_protocol_valid_region import (  # noqa: E402
    get_anchor, length_header, C_ANCHOR, C_INVALID, C_VALID,
    PacketConstraintEnforcer, PSH, ACK,
)
from pa_xai.ig.explainer import _gauss_legendre_alphas  # noqa: E402

OUT = Path("docs/paper/figures")
N_STEPS = 50
PCAP = "data/cicresearch.ca/CICDataset/CIC-IDS-2017/pcaps"  # optional; falls back to recorded anchor


def draw_length_panel(ax, anchor, alphas):
    H = length_header("tcp")
    x_in = float(anchor.payload_size)
    y_in = H + x_in                       # input, on the valid line
    x_pa = 0.38 * x_in                    # PA prototype: a real on-line flow (schematic)
    y_pa = H + x_pa

    # valid line + band
    xs = np.linspace(0, x_in * 1.15, 200)
    ax.plot(xs, H + xs, color="k", lw=1.4, zorder=2)
    ax.fill_between(xs, H + xs - 1.0, H + xs + 1.0, color="k", alpha=0.06, zorder=1)

    # standard path: origin -> input, points alpha*(x_in, y_in); off-line by H(1-alpha)
    sx = alphas * x_in
    sy = alphas * y_in
    ax.plot([0, x_in], [0, y_in], color=C_INVALID, lw=1.0, ls="--", zorder=3)
    ax.scatter(sx, sy, s=14, color=C_INVALID, marker="o", zorder=4, label="standard IG path")
    ax.scatter([0], [0], s=150, color=C_INVALID, marker="X", zorder=6,
               edgecolor="k", linewidth=0.6, label="standard baseline (all-zeros: no packet)")

    # PA path: prototype -> input, stays on the line
    px = x_pa + alphas * (x_in - x_pa)
    py = y_pa + alphas * (y_in - y_pa)
    ax.plot([x_pa, x_in], [y_pa, y_in], color=C_VALID, lw=1.0, zorder=3)
    ax.scatter(px, py, s=14, color=C_VALID, marker="s", zorder=4, label="PA-IG path")
    ax.scatter([x_pa], [y_pa], s=150, color=C_VALID, marker="D", zorder=6,
               edgecolor="k", linewidth=0.6, label="PA baseline (real benign flow)")
    ax.scatter([x_in], [y_in], s=220, color=C_ANCHOR, marker="*", zorder=7,
               edgecolor="k", linewidth=0.6, label="explained flow (real)")

    # validity stats
    std_valid = np.mean(np.abs(sy - (H + sx)) <= 1.0) * 100
    pa_valid = np.mean(np.abs(py - (H + px)) <= 1.0) * 100
    ax.text(0.03, 0.97, f"path on valid region:\n standard {std_valid:.0f}%   PA {pa_valid:.0f}%",
            transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    ax.annotate("valid region y = H + x\ndoes not pass through 0",
                xy=(x_in * 0.5, H + x_in * 0.5), xytext=(x_in * 0.52, H * 0.2),
                fontsize=8, color="0.3",
                arrowprops=dict(arrowstyle="->", color="0.5", lw=0.8))
    ax.set_xlabel("payload size (bytes)")
    ax.set_ylabel("IP total length (bytes)")
    ax.set_title("(a) continuous length plane (TCP)")
    ax.set_xlim(-x_in * 0.06, x_in * 1.12)
    ax.set_ylim(-H * 0.3, y_in * 1.08)


def draw_flag_panel(ax, anchor, alphas):
    enf = PacketConstraintEnforcer()
    original = anchor.tcp_flags if anchor.tcp_flags is not None else (PSH | ACK)

    def realizable(v):
        b = int(v) & 0xFF
        return enf._repair_tcp_flags(b, original) == b

    # realizable flag lattice near the flow's state
    lo, hi = 0, max(int(original) + 8, 32)
    ticks = [v for v in range(lo, hi + 1) if realizable(v)]
    for t in ticks:
        ax.axvline(t, color=C_VALID, lw=1.2, alpha=0.5, zorder=1)
    ax.scatter(ticks, [0.5] * len(ticks), marker="|", s=260, color=C_VALID, zorder=2,
               label="realizable flag states")

    # standard IG: fractional sweep alpha * original
    sflags = alphas * float(original)
    jit = np.linspace(0.2, 0.8, len(sflags))
    ax.scatter(sflags, jit, s=14, color=C_INVALID, marker="o", zorder=3, label="standard IG path (fractional)")
    ax.scatter([0], [0.5], s=150, color=C_INVALID, marker="X", zorder=5, edgecolor="k",
               linewidth=0.6, label="standard baseline (null flag byte)")
    ex = next((v for v in sflags if abs(v - round(v)) > 0.15), sflags[len(sflags)//2])
    ax.annotate(f"e.g. flags = {ex:.2f}\n(fractional, impossible)",
                xy=(ex, 0.5), xytext=(ex, 0.05), fontsize=8, color=C_INVALID, ha="center",
                arrowprops=dict(arrowstyle="->", color=C_INVALID, lw=0.8))

    # PA: exactly two real states (prototype flag + input flag), no intermediates
    proto_flag = ACK  # a real benign flag state (schematic prototype)
    ax.scatter([proto_flag, original], [0.5, 0.5], s=120, color=C_VALID, marker="D",
               zorder=6, edgecolor="k", linewidth=0.6, label="PA: prototype + input (2 real states)")
    ax.annotate("", xy=(original, 0.62), xytext=(proto_flag, 0.62),
                arrowprops=dict(arrowstyle="<->", color=C_VALID, lw=1.0))
    ax.text((proto_flag + original) / 2, 0.66, "exact discrete step\n(0 intermediate states)",
            fontsize=8, color=C_VALID, ha="center", va="bottom")

    std_pct = np.mean([abs(v - round(v)) < 1e-9 and realizable(round(v)) for v in sflags]) * 100
    ax.text(0.03, 0.97, f"standard IG evaluates {len(sflags)}/{len(sflags)} fractional flag bytes ({std_pct:.0f}% realizable)",
            transform=ax.transAxes, va="top", ha="left", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    ax.set_xlabel("TCP flag byte")
    ax.set_yticks([])
    ax.set_title("(b) discrete flag byte")
    ax.set_xlim(-2, hi + 2)
    ax.set_ylim(0, 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, alphas = _gauss_legendre_alphas(N_STEPS)
    alphas = np.asarray(alphas)
    anchor = get_anchor("tcp", PCAP, target_payload=504)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    draw_length_panel(axes[0], anchor, alphas)
    draw_flag_panel(axes[1], anchor, alphas)
    handles = [
        Line2D([], [], color=C_INVALID, marker="X", ls="--", label="standard: zero baseline + fractional path"),
        Line2D([], [], color=C_VALID, marker="D", ls="-", label="PA: real prototype + realizable path"),
        Line2D([], [], color=C_ANCHOR, marker="*", ls="", label="explained flow"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "gradient_path_region.pdf", bbox_inches="tight")
    fig.savefig(OUT / "gradient_path_region.png", dpi=200, bbox_inches="tight")
    print("wrote", OUT / "gradient_path_region.pdf")


if __name__ == "__main__":
    main()
