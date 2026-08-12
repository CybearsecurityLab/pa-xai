"""Publication figure: protocol-VALID region vs the INVALID region a naive
(unconstrained Gaussian) perturbation method produces, for NIDS XAI.

Motivation (a reviewer): a repaired feature vector may still be impossible as
an actual packet trace. This figure quantifies and visualizes the fraction of
standard vs protocol-aware (PA) perturbations that pass explicit packet-level
validity checks, using the EXACT invariants from
``pa_xai/pcap/packet_constraints.py``:

  * UDP:  udp_length      = UDP_HEADER_SIZE(8)  + payload_size
          ip_total_length = IP_HEADER_SIZE(20)  + 8 + payload_size
  * TCP:  ip_total_length = IP_HEADER_SIZE(20)  + TCP_HEADER_SIZE(20) + payload_size
          tcp_flags in the discrete realizable SYN/ACK/RST/FIN set (via repair).

Anchors are sampled from REAL benign CIC-IDS-2017 packets (Monday = benign day).
A naive Gaussian neighborhood (what unconstrained SHAP/LIME perturbs) scatters
points off the deterministic length lattice and produces fractional TCP flags;
projecting onto the constraint (PA) restores 100% validity.

Outputs (written to docs/paper/figures/):
  * protocol_valid_region_tcp_udp.png / .pdf   -- 3-panel figure
  * protocol_valid_region_tcp_udp.json         -- anchors, sigma, N, validity %

The anchor samples are cut from the real benign Monday capture; regenerate them
with (paths relative to the CIC-IDS-2017 data root):

  mkdir -p /tmp/pa_pcap_sample
  tcpdump -r Monday-WorkingHours.pcap -w /tmp/pa_pcap_sample/tcp_sample.pcap \
          -c 5000 'tcp and greater 400'
  tcpdump -r Monday-WorkingHours.pcap -w /tmp/pa_pcap_sample/udp_sample.pcap \
          -c 5000 'udp and greater 200'

Run:
  uv run --no-sync python experiments/1/plot_protocol_valid_region.py

Reproducible: numpy default_rng(42). Repo rule: no bare/broad except.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from pa_xai.pcap.packet_constraints import (
    IP_HEADER_SIZE,
    TCP_HEADER_SIZE,
    UDP_HEADER_SIZE,
    PacketConstraintEnforcer,
    FIN,
    SYN,
    RST,
    PSH,
    ACK,
    URG,
)

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
SEED = 42
N_POINTS = 500
SIGMA = 60.0            # Gaussian std on BOTH axes (payload + length), ~= 12% of
                        # a typical TCP payload scale -> visibly comparable spread.
LEN_TOL = 0.5           # a point is length-valid iff it rounds onto the exact
                        # integer lattice y == HEADER + round(x)  (>=0, <= MTU).
MTU = 1500              # standard Ethernet MTU for the total-length ceiling.

# Okabe-Ito colorblind-safe palette. Identity is ALSO carried by marker shape,
# so the figure never relies on color alone (green/red CVD-safe here).
C_VALID = "#009E73"     # bluish green  -> protocol-valid
C_INVALID = "#D55E00"   # vermillion    -> off-manifold / impossible
C_ANCHOR = "#0072B2"    # blue          -> real benign anchor packet
C_LINE = "#000000"      # valid-region line

MON_PCAP = ("${PA_XAI_DATA_ROOT:-data/cicresearch.ca}/CICDataset/CIC-IDS-2017/"
            "download.php?file=CIC-IDS-2017%2FPCAPs%2FMonday-WorkingHours.pcap")
TCP_SAMPLE = "/tmp/pa_pcap_sample/tcp_sample.pcap"
UDP_SAMPLE = "/tmp/pa_pcap_sample/udp_sample.pcap"

# Canonical realizable TCP flag states (integer flag bytes) for the discrete
# panel. Names for annotation.
FLAG_STATES = {
    SYN: "SYN",
    SYN | ACK: "SYN-ACK",
    ACK: "ACK",
    PSH | ACK: "PSH-ACK",
    FIN | ACK: "FIN-ACK",
    RST: "RST",
    RST | ACK: "RST-ACK",
}


@dataclass
class Anchor:
    protocol: str
    payload_size: int
    ip_total_length: int
    udp_length: int | None
    tcp_flags: int | None
    ip_ttl: int
    source: str  # "real-pcap:<path>" or "synthetic"


# ----------------------------------------------------------------------------
# Anchor sourcing: REAL pcap first, synthetic fallback
# ----------------------------------------------------------------------------
def _load_real_anchor(proto: str, path: str, target_payload: int) -> Anchor | None:
    """Parse a small real-pcap sample and return the packet whose payload is
    closest to ``target_payload`` (for a visually centered cloud)."""
    from pa_xai.pcap.parser import PcapParser

    try:
        pkts = PcapParser().parse_packets(path)
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"[warn] could not parse {path}: {exc}")
        return None

    cand = [p for p in pkts if p.protocol == proto and p.payload_size > 0]
    if not cand:
        print(f"[warn] no {proto} packets with payload in {path}")
        return None

    best = min(cand, key=lambda p: abs(p.payload_size - target_payload))
    return Anchor(
        protocol=proto,
        payload_size=int(best.payload_size),
        ip_total_length=int(best.ip_total_length),
        udp_length=None if best.udp_length is None else int(best.udp_length),
        tcp_flags=None if best.tcp_flags is None else int(best.tcp_flags),
        ip_ttl=int(best.ip_ttl),
        source=f"real-pcap:{path}",
    )


def _synthetic_anchor(proto: str) -> Anchor:
    """Fallback anchors with realistic field values (used ONLY if no pcap loads)."""
    if proto == "tcp":
        payload = 504
        return Anchor("tcp", payload, IP_HEADER_SIZE + TCP_HEADER_SIZE + payload,
                      None, PSH | ACK, 128, "synthetic")
    payload = 289
    return Anchor("udp", payload, IP_HEADER_SIZE + UDP_HEADER_SIZE + payload,
                  UDP_HEADER_SIZE + payload, None, 128, "synthetic")


def _load_recorded_anchor(proto: str) -> Anchor | None:
    """Reuse the previously recorded REAL anchor from the sibling JSON when the
    source pcap sample is not present on this machine. Keeps the figure
    reproducible with real-traffic provenance instead of silently downgrading to
    the synthetic fallback (the recorded values came from the real CIC-IDS-2017
    benign PCAP on the original run)."""
    js = Path("docs/paper/figures/protocol_valid_region_tcp_udp.json")
    try:
        meta = json.loads(js.read_text())
        a = dict(meta["anchors"][proto])
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"[warn] could not reuse recorded anchor for {proto}: {exc}")
        return None
    if not str(a.get("source", "")).startswith("real"):
        return None
    return Anchor(**a)


def get_anchor(proto: str, path: str, target_payload: int) -> Anchor:
    a = _load_real_anchor(proto, path, target_payload)
    if a is not None:
        return a
    a = _load_recorded_anchor(proto)
    if a is not None:
        print(f"[info] reusing recorded REAL {proto} anchor (pcap sample absent)")
        return a
    print(f"[warn] falling back to SYNTHETIC anchor for {proto}")
    return _synthetic_anchor(proto)


# ----------------------------------------------------------------------------
# Continuous length-lattice panels (TCP / UDP)
# ----------------------------------------------------------------------------
def length_header(proto: str) -> int:
    """Header offset for the (payload -> total-length) valid line."""
    if proto == "tcp":
        # y = ip_total_length
        return IP_HEADER_SIZE + TCP_HEADER_SIZE
    # udp: y = udp_length (cleanest single-constraint line: udp_length = 8 + payload)
    return UDP_HEADER_SIZE


def make_cloud(rng: np.random.Generator, anchor_x: float, anchor_y: float):
    """Base (unconstrained) Gaussian neighborhood on both axes independently."""
    xs = anchor_x + rng.normal(0.0, SIGMA, N_POINTS)
    ys = anchor_y + rng.normal(0.0, SIGMA, N_POINTS)
    return xs, ys


def is_length_valid(x: np.ndarray, y: np.ndarray, header: int) -> np.ndarray:
    """Exact packet-level check: a (payload, total-length) pair is realizable iff
    it lands on the integer lattice y == header + round(x), with 0 <= payload and
    total-length <= MTU. Continuous Gaussian noise almost never satisfies this."""
    px = np.round(x)
    py = np.round(y)
    on_line = np.abs(py - (header + px)) <= LEN_TOL
    in_range = (px >= 0) & (py >= header) & (py <= MTU)
    return on_line & in_range


def project_length(x: np.ndarray, header: int):
    """PA projection: snap payload to integer, y to header + payload, clamp to MTU."""
    px = np.clip(np.round(x), 0, MTU - header)
    py = header + px
    return px, py


def draw_length_panel(ax, proto: str, anchor: Anchor, rng: np.random.Generator):
    header = length_header(proto)
    anchor_x = float(anchor.payload_size)
    anchor_y = float(header + anchor.payload_size)  # exactly on line by construction

    xs, ys = make_cloud(rng, anchor_x, anchor_y)
    base_valid = is_length_valid(xs, ys, header)
    px, py = project_length(xs, header)
    pa_valid = is_length_valid(px, py, header)  # sanity: all True

    base_pct = 100.0 * base_valid.mean()
    pa_pct = 100.0 * pa_valid.mean()

    # Plot ranges centered on the cloud.
    xlo = max(0.0, anchor_x - 3.4 * SIGMA)
    xhi = anchor_x + 3.4 * SIGMA
    ylo = anchor_y - 3.4 * SIGMA
    yhi = anchor_y + 3.4 * SIGMA

    # --- valid region: the deterministic line y = header + x -----------------
    lx = np.array([xlo, xhi])
    ax.plot(lx, header + lx, color=C_LINE, lw=2.0, zorder=2,
            label="protocol-valid line  y = %d + payload" % header)
    # subtle band to read as a "region"
    ax.fill_between(lx, header + lx - 1.0, header + lx + 1.0,
                    color=C_VALID, alpha=0.18, zorder=1)

    # --- base cloud: green if (rarely) valid, red if invalid -----------------
    inv = ~base_valid
    ax.scatter(xs[inv], ys[inv], s=14, c=C_INVALID, marker="o",
               alpha=0.55, linewidths=0, zorder=3,
               label="base: off-manifold (invalid)")
    if base_valid.any():
        ax.scatter(xs[base_valid], ys[base_valid], s=26, c=C_VALID, marker="D",
                   edgecolors="white", linewidths=0.4, zorder=5,
                   label="base: on-lattice (valid)")

    # --- PA cloud: all snapped onto the line ---------------------------------
    ax.scatter(px, py, s=12, c=C_VALID, marker="s", alpha=0.45, linewidths=0,
               zorder=4, label="PA: projected onto valid region")

    # --- anchor --------------------------------------------------------------
    ax.scatter([anchor_x], [anchor_y], s=240, c=C_ANCHOR, marker="*",
               edgecolors="white", linewidths=0.8, zorder=6,
               label="real benign anchor")

    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_xlabel("payload_size (bytes)")
    ylab = "ip_total_length (bytes)" if proto == "tcp" else "udp_length (bytes)"
    ax.set_ylabel(ylab)
    title = "TCP flow" if proto == "tcp" else "UDP flow"
    ax.set_title(title, fontweight="bold")
    ax.grid(True, color="0.9", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax.text(0.03, 0.97,
            "base valid: %.1f%%   |   PA valid: %.0f%%" % (base_pct, pa_pct),
            transform=ax.transAxes, va="top", ha="left", fontsize=10,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6", alpha=0.9))

    return {
        "protocol": proto,
        "y_axis": ylab,
        "header_offset": header,
        "anchor_payload_size": anchor.payload_size,
        "anchor_y_value": int(anchor_y),
        "base_valid_pct": round(base_pct, 2),
        "pa_valid_pct": round(pa_pct, 2),
        "n_base_valid": int(base_valid.sum()),
        "n_pa_valid": int(pa_valid.sum()),
    }


# ----------------------------------------------------------------------------
# Discrete TCP-flag panel (the "fractional TCP flags" headline)
# ----------------------------------------------------------------------------
def repair_flags(values: np.ndarray, original: int) -> np.ndarray:
    """Round fractional flag bytes to int and repair to the nearest realizable
    state via the exact PacketConstraintEnforcer logic."""
    enf = PacketConstraintEnforcer()
    out = np.empty_like(values, dtype=int)
    for i, v in enumerate(values):
        out[i] = enf._repair_tcp_flags(int(round(v)) & 0xFF, original)
    return out


def draw_flag_panel(ax, anchor: Anchor, rng: np.random.Generator):
    enf = PacketConstraintEnforcer()
    original = anchor.tcp_flags if anchor.tcp_flags is not None else (PSH | ACK)

    def realizable(v_int: int) -> bool:
        """Faithful validity: an integer flag byte is realizable for this flow
        iff it is a fixed point of the exact repair logic (repair is idempotent),
        i.e. the enforcer would leave it unchanged."""
        b = v_int & 0xFF
        return enf._repair_tcp_flags(b, original) == b

    # Base: fractional Gaussian perturbation of the flag byte -> NON-realizable.
    sigma_flag = 6.0
    base = float(original) + rng.normal(0.0, sigma_flag, N_POINTS)
    # A flag byte is realizable iff it is an integer AND a realizable state.
    is_int = np.abs(base - np.round(base)) <= 1e-9
    in_set = np.array([realizable(int(round(v))) for v in base])
    base_valid = is_int & in_set  # ~0: continuous noise is never exactly integer
    base_pct = 100.0 * base_valid.mean()

    # PA: repair to nearest realizable state.
    pa = repair_flags(base, original)
    pa_valid = np.array([realizable(int(v)) for v in pa])
    pa_pct = 100.0 * pa_valid.mean()

    # y-jitter just for visual density.
    jitter = rng.uniform(0.15, 0.85, N_POINTS)

    # Center the panel on the realizable states NEAR the anchor (they all carry the
    # anchor's ACK bit, so they cluster well above 0). Using a symmetric window
    # around that cluster keeps the discrete lattice + base cloud in the middle of
    # the axis instead of bunched against the right edge.
    _near = [v for v in range(max(0, original - 20), original + 21) if realizable(v)]
    if _near:
        _c = 0.5 * (min(_near) + max(_near))
        _half = 0.5 * (max(_near) - min(_near)) + 8.0
    else:  # degenerate: only the anchor is realizable
        _c, _half = float(original), 12.0
    lo, hi = _c - _half, _c + _half

    def flag_name(v: int) -> str:
        bits = [("URG", URG), ("ACK", ACK), ("PSH", PSH),
                ("RST", RST), ("SYN", SYN), ("FIN", FIN)]
        parts = [n for n, b in bits if v & b]
        return "-".join(parts) if parts else "0"

    # valid lattice: vertical ticks at each FLOW-REALIZABLE integer flag state
    # in view (fixed points of the exact repair for this flow). Labels rotated
    # vertical to avoid collision between adjacent states (e.g. 16/17, 24/25).
    realizable_in_view = [v for v in range(max(0, int(np.floor(lo))),
                                            min(255, int(np.ceil(hi))) + 1)
                          if realizable(v)]
    for fv in realizable_in_view:
        ax.axvline(fv, color=C_VALID, lw=1.3, alpha=0.5, zorder=1)
        ax.text(fv, 1.03, "%d %s" % (fv, flag_name(fv)), ha="center", va="bottom",
                fontsize=7.5, color="0.25", rotation=90)

    # base fractional cloud (red, on a lower band)
    yb = 0.15 + 0.25 * jitter
    ax.scatter(base, yb, s=16, c=C_INVALID, marker="o", alpha=0.6, linewidths=0,
               zorder=3, label="base: fractional flag byte (non-realizable)")

    # PA snapped cloud (green, on an upper band, tiny x-jitter so overlaps show)
    yp = 0.62 + 0.25 * jitter
    ax.scatter(pa + rng.uniform(-0.12, 0.12, N_POINTS), yp, s=16, c=C_VALID,
               marker="s", alpha=0.6, linewidths=0, zorder=3,
               label="PA: snapped to realizable state")

    # anchor
    ax.scatter([original], [0.5], s=240, c=C_ANCHOR, marker="*",
               edgecolors="white", linewidths=0.8, zorder=6,
               label="real benign anchor (flags=%d)" % original)

    # annotate one representative fractional example
    ex = base[np.argmax(np.abs(base - np.round(base)))]
    ax.annotate("e.g. flags=%.2f\n(fractional -> impossible)" % ex,
                xy=(ex, 0.28), xytext=(ex, -0.18),
                ha="center", fontsize=8, color=C_INVALID,
                arrowprops=dict(arrowstyle="->", color=C_INVALID, lw=1.0))

    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.28, 1.35)
    ax.set_yticks([])
    ax.set_xlabel("tcp_flags byte value\n(FIN=1, SYN=2, RST=4, PSH=8, ACK=16, URG=32)",
                  fontsize=9)
    ax.set_title("TCP flags: realizable vs fractional", fontweight="bold")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)

    ax.text(0.015, 0.50,
            "base valid: %.1f%%   |   PA valid: %.0f%%" % (base_pct, pa_pct),
            transform=ax.transAxes, va="center", ha="left", fontsize=10,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6", alpha=0.9))

    return {
        "protocol": "tcp-flags",
        "anchor_flags": int(original),
        "valid_states": sorted(v for v in range(256) if realizable(v)),
        "sigma_flag": sigma_flag,
        "base_valid_pct": round(base_pct, 2),
        "pa_valid_pct": round(pa_pct, 2),
        "n_base_valid": int(base_valid.sum()),
        "n_pa_valid": int(pa_valid.sum()),
    }


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    rng = np.random.default_rng(SEED)

    tcp_anchor = get_anchor("tcp", TCP_SAMPLE, target_payload=500)
    udp_anchor = get_anchor("udp", UDP_SAMPLE, target_payload=300)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "figure.dpi": 110,
    })

    fig = plt.figure(figsize=(16.5, 4.8))
    gs = fig.add_gridspec(1, 3, wspace=0.30)
    ax_tcp = fig.add_subplot(gs[0, 0])
    ax_udp = fig.add_subplot(gs[0, 1])
    ax_flag = fig.add_subplot(gs[0, 2])

    stats = {"tcp": draw_length_panel(ax_tcp, "tcp", tcp_anchor, rng),
             "udp": draw_length_panel(ax_udp, "udp", udp_anchor, rng),
             "tcp_flags": draw_flag_panel(ax_flag, tcp_anchor, rng)}

    # shared legend for the top row
    handles = [
        Line2D([0], [0], color=C_LINE, lw=2.0, label="protocol-valid region (line)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=C_ANCHOR,
               markeredgecolor="white", markersize=15, label="real benign anchor"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_INVALID,
               markersize=9, label="base perturbation: invalid"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_VALID,
               markersize=9, label="PA perturbation: valid"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.07), fontsize=10)

    fig.suptitle(
        "Protocol-valid region vs. unconstrained (Gaussian) perturbations in NIDS XAI",
        y=1.20, fontsize=14, fontweight="bold")


    out_dir = Path("docs/paper/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / "protocol_valid_region_tcp_udp.png"
    pdf = out_dir / "protocol_valid_region_tcp_udp.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    meta = {
        "seed": SEED,
        "n_points": N_POINTS,
        "sigma_length_axes": SIGMA,
        "length_tolerance": LEN_TOL,
        "mtu": MTU,
        "anchor_source_kind": ("real-pcap"
                               if tcp_anchor.source.startswith("real")
                               else "synthetic"),
        "source_pcap_original": MON_PCAP,
        "source_pcap_tcp_sample": TCP_SAMPLE if tcp_anchor.source.startswith("real") else None,
        "source_pcap_udp_sample": UDP_SAMPLE if udp_anchor.source.startswith("real") else None,
        "anchors": {
            "tcp": tcp_anchor.__dict__,
            "udp": udp_anchor.__dict__,
        },
        "panels": stats,
        "constraints": {
            "tcp": "ip_total_length = %d + payload_size" % (IP_HEADER_SIZE + TCP_HEADER_SIZE),
            "udp_len": "udp_length = %d + payload_size" % UDP_HEADER_SIZE,
            "udp_total": "ip_total_length = %d + payload_size" % (IP_HEADER_SIZE + UDP_HEADER_SIZE),
            "tcp_flags": "flags in discrete realizable SYN/ACK/RST/FIN set",
        },
    }
    js = out_dir / "protocol_valid_region_tcp_udp.json"
    js.write_text(json.dumps(meta, indent=2))

    print("Wrote:", png)
    print("Wrote:", pdf)
    print("Wrote:", js)
    for k, v in stats.items():
        print("  %-10s base_valid=%5.1f%%  pa_valid=%5.1f%%"
              % (k, v["base_valid_pct"], v["pa_valid_pct"]))


if __name__ == "__main__":
    main()
