"""GOLD-STANDARD external protocol validator using tshark (Wireshark's CLI
dissector), for the D1.3 protocol-tier validity experiment.

Motivation
----------
The scapy external validator (experiments/1/exp_protocol_validity.py) proves a
perturbed flow *serializes to wire bytes and round-trips its L3/L4 headers*.
a reviewer asked us to go further and validate perturbations with a real
protocol *parser*. tshark (Wireshark) is that parser: it runs the exact same
dissection engine an analyst / IDS would, and flags any structural malformation
or protocol error. This module drives tshark over the SAME serialized .pcap the
experiment produces, so scapy-vs-tshark is apples-to-apples.

Validity rule (transport-tier scoped)
-------------------------------------
The perturbation and both external validators act on L2-L4 header fields only;
payload bytes are never a validated dimension. To keep tshark scoped to exactly
that structure -- and to stop a synthetic all-zero payload on a well-known port
(e.g. 53) from being spuriously dissected as a malformed application message
(DNS/kip/http ...), which is an artifact of the payload, not the header
perturbation -- packets are serialized for tshark with an EMPTY transport
payload. The header bytes are identical to the scapy pcap; only the (unvalidated)
payload is dropped.

A packet is tshark-VALID iff, after dissection:
  (a) the expected L4 token (`tcp` / `udp` / `icmp`) appears in `frame.protocols`
      -- i.e. the transport layer dissected, it is not `data` / `_ws.short`; AND
  (b) `_ws.malformed.expert` is empty (no ContainedBadField malformation); AND
  (c) no expert-info record reaches ERROR severity (PI_ERROR = 0x00800000).

Notes on severity: Wireshark expert severities are a bitfield --
COMMENT 0x100000, CHAT 0x200000, NOTE 0x400000, WARN 0x600000, ERROR 0x800000.
We invalidate only on ERROR (and on the dedicated malformed field). CHAT-level
notes (e.g. "Connection establish request (SYN)") and WARN-level tcp.analysis
flags (out-of-order / ACKed-unseen-segment) are EXPECTED artifacts of dissecting
isolated synthetic flows in isolation and are NOT protocol malformations, so they
do not invalidate a packet. A genuine header corruption still surfaces either as
the malformed field or as an ERROR-severity expert record (e.g. "IPv4 total
length exceeds packet length"), both of which we catch.

Environment
-----------
tshark here is a no-root local install under $HOME/opt/tshark; the plugin/data
dirs matter for correct dissection and MUST be exported into tshark's process
environment (build_tshark_env()).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass

# Wireshark expert-info severity bit for ERROR (epan/proto.h PI_ERROR).
PI_ERROR = 0x00800000

_TSHARK_HOME = os.path.join(os.path.expanduser("~"), "opt", "tshark")


def _home_install_bin() -> str | None:
    """Path to the no-root $HOME/opt/tshark binary, if that install exists.

    Historically (Kodiak) tshark was a no-root local install under
    $HOME/opt/tshark and needed WIRESHARK_DATA_DIR/WIRESHARK_PLUGIN_DIR
    overrides. That directory does not exist on the local L40 box; there the
    system tshark on PATH is used instead (see _system_bin / probe()).
    """
    bin_path = os.path.join(_TSHARK_HOME, "usr", "bin", "tshark")
    return bin_path if os.path.exists(bin_path) else None


def _system_bin() -> str | None:
    """Path to a system tshark on PATH (needs no WIRESHARK_* overrides)."""
    return shutil.which("tshark")


def build_tshark_env() -> dict:
    """Return the process environment tshark should run under.

    If the $HOME/opt/tshark no-root install is present, export its
    PATH/LD_LIBRARY_PATH/WIRESHARK_DATA_DIR/WIRESHARK_PLUGIN_DIR (required for
    correct dissection with that build). Otherwise fall back to a plain
    os.environ copy: a system tshark (e.g. distro package) already resolves its
    own data/plugin dirs, so no overrides are needed.
    """
    env = dict(os.environ)
    if _home_install_bin() is None:
        # System tshark: no WIRESHARK_* overrides required.
        return env
    bin_dir = os.path.join(_TSHARK_HOME, "usr", "bin")
    lib_dir = os.path.join(_TSHARK_HOME, "usr", "lib64")
    env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = lib_dir + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    env["WIRESHARK_DATA_DIR"] = os.path.join(_TSHARK_HOME, "usr", "share", "wireshark")
    env["WIRESHARK_PLUGIN_DIR"] = os.path.join(lib_dir, "wireshark", "plugins")
    return env


def _tshark_bin(env: dict) -> str | None:
    """Resolve the tshark binary: $HOME/opt/tshark install first, else system
    tshark on PATH. Returns None if neither is available."""
    home = _home_install_bin()
    if home is not None:
        return home
    return _system_bin()


def probe() -> tuple[bool, str | None]:
    """Return (available, version_string). Never raises."""
    env = build_tshark_env()
    bin_path = _tshark_bin(env)
    if not bin_path or not os.path.exists(bin_path):
        return False, None
    try:
        out = subprocess.run(
            [bin_path, "--version"], env=env, capture_output=True,
            text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return False, None
    if out.returncode != 0:
        return False, None
    first = (out.stdout or "").splitlines()
    return True, (first[0].strip() if first else None)


@dataclass
class FrameRecord:
    """Per-frame tshark dissection result."""
    protocols: str          # e.g. "eth:ethertype:ip:tcp"
    malformed: bool         # _ws.malformed.expert nonempty
    max_severity: int       # max of _ws.expert.severity values (0 if none)


# Fields requested from tshark, in order. -T fields emits one tab-separated line
# per frame; multi-valued fields are comma-joined by tshark's default aggregator.
_FIELDS = ["frame.number", "frame.protocols", "_ws.malformed.expert",
           "_ws.expert.severity"]


def dissect_pcap(pcap_path: str, env: dict | None = None) -> list[FrameRecord]:
    """Run tshark ONCE over pcap_path and return one FrameRecord per frame,
    in capture order. Raises RuntimeError if tshark fails to run.

    -n disables name resolution (faster, no network). Application-layer
    dissection is neutralised upstream by writing empty transport payloads, so
    no --disable-protocol gymnastics are needed.
    """
    if env is None:
        env = build_tshark_env()
    bin_path = _tshark_bin(env)
    if not bin_path:
        raise RuntimeError("tshark not available (no $HOME/opt/tshark install "
                           "and none on PATH)")
    cmd = [bin_path, "-r", pcap_path, "-n", "-T", "fields"]
    for f in _FIELDS:
        cmd += ["-e", f]
    try:
        out = subprocess.run(cmd, env=env, capture_output=True, text=True,
                             timeout=600)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"tshark invocation failed: {exc}") from exc
    if out.returncode != 0:
        raise RuntimeError(
            f"tshark exited {out.returncode} on {pcap_path}: "
            f"{(out.stderr or '').strip()[:400]}")

    records: list[FrameRecord] = []
    for line in out.stdout.splitlines():
        # exactly len(_FIELDS) columns, tab-separated (trailing empties kept)
        cols = line.split("\t")
        if len(cols) < len(_FIELDS):
            cols += [""] * (len(_FIELDS) - len(cols))
        protocols = cols[1]
        malformed = bool(cols[2].strip())
        max_sev = 0
        for tok in cols[3].split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                max_sev = max(max_sev, int(tok))
            except ValueError:
                continue
        records.append(FrameRecord(protocols=protocols, malformed=malformed,
                                   max_severity=max_sev))
    return records


def packet_valid(rec: FrameRecord, expected_l4: str) -> tuple[bool, str]:
    """Apply the transport-tier validity rule to one frame.

    Returns (is_valid, reason). reason is "" when valid, else a short tag naming
    the first failing condition (useful for reporting enforcer gaps).
    """
    tokens = rec.protocols.split(":") if rec.protocols else []
    if expected_l4 not in tokens:
        return False, f"missing_l4:{expected_l4}:{rec.protocols or 'none'}"
    if rec.malformed:
        return False, "malformed"
    if rec.max_severity >= PI_ERROR:
        return False, f"expert_error:0x{rec.max_severity:06x}"
    return True, ""
