#!/usr/bin/env python3
"""D1.3 -- PROTOCOL-TIER (tier-3) validity-rate experiment for PA-XAI.

Purpose (answers reviewers B & C who demanded protocol-parser validation of
perturbations): measure the *first-pass* semantic-acceptance rate of perturbed
PCAP flows, comparing

    STD arm  : raw Gaussian header perturbation, NO constraint enforcement
    PA  arm  : the same perturbation followed by the packet+flow constraint
               enforcers (PacketConstraintEnforcer / FlowConstraintEnforcer)

across several attack classes spanning protocol diversity on CIC-IDS-2017.

    NOTE (Jul 2026): tshark (Wireshark 3.4.10, a no-root local install) is now
    available on the cluster and is wired in as the GOLD-STANDARD external
    validator (--validator {scapy,tshark,both}, default both). It dissects the
    same serialized flows with the real Wireshark engine and answers reviewer
    a reviewer's demand to "validate generated perturbations with a protocol parser".
    See pa_xai/pcap/tshark_validator.py for the exact validity rule.

Why "first-pass" and not the pipeline output:
    PcapPipeline.generate_neighborhood rejection-samples until it has N valid
    flows and discards the attempt count, so its output is 100%-valid BY
    CONSTRUCTION -- a tautology, not a measurement. Here we perturb a seed flow
    ONCE per attempt and count first-try passes / total attempts, and separately
    report the PA rejection overhead (attempts per accepted sample).

Up to three independent validators are reported side by side:
    in-house  : SemanticChecker.check_flow  (same codebase as the enforcer)
    scapy     : serialize each perturbed flow to a real .pcap with scapy and
                re-parse it (scapy strictly rejects out-of-range header fields at
                build time and we additionally check header round-trip fidelity).
                scapy is a third-party library independent of both SemanticChecker
                and the stackforge parser used by the pipeline.
    tshark    : dissect the serialized flow with tshark (Wireshark 3.4.10), the
                GOLD-STANDARD protocol parser -- the same engine an analyst/IDS
                runs. A packet is tshark-valid iff the transport layer dissects
                (expected L4 in frame.protocols), tshark reports NO malformed
                dissection, and NO ERROR-severity expert info. tshark validates
                the SAME flows scapy does (empty transport payload so app-layer
                dissectors do not misfire on synthetic zero payloads; header bytes
                are identical). See pa_xai/pcap/tshark_validator.py.

Together they defeat the "self-graded homework" objection: two third-party
parsers (scapy, Wireshark) independent of both SemanticChecker and the pipeline.

SCOPE: this validates the PCAP-pipeline's TIER-3 (protocol-parser) validity of
perturbations. It says NOTHING about the tabular PA-LIME variants, which remain
TIER-1 (feature-range/constraint) validity. That distinction is deliberate.

Work is BOUNDED: only the first --max-packets packets of each PCAP are read
(stackforge stops early via count=), grouped into flows by 5-tuple; whole 8-11GB
files are never parsed. Run this on a batch node, never the login node.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from pa_xai.pcap.parser import ParsedPacket, ParsedFlow
from pa_xai.pcap.perturbation import PacketPerturbator
from pa_xai.pcap.packet_constraints import PacketConstraintEnforcer, FlowConstraintEnforcer
from pa_xai.pcap.flow_perturbation import FlowPerturbator
from pa_xai.pcap.semantic_checker import SemanticChecker
from pa_xai.pcap import tshark_validator as tv

# Absolute local (L40 box) path to the CIC-IDS-2017 day PCAPs. Historically this
# was the relative HPC-era path "data/cicresearch.ca/..."; pinned absolute so the
# run is cwd-independent. Override with --data-dir if the data moves.
CIC_DATA_DIR = "/home/resbears/Downloads/data/cicresearch.ca/CICDataset/CIC-IDS-2017"

# CSE-CIC-IDS2018: the wire-tier needs only a handful of per-host capture members
# (selectively extracted from the day pcap.zip archives; see
# docs/CSE_WIRE_TIER_PLAN.md). They live here with a .pcap suffix. Unlike CIC's
# whole-day captures, CSE captures are PER HOST, so the labeling approximation is
# tighter (a victim-host capture during the attack window is dominated by the
# attack traffic) -- but CSE has NO benign-only day, so the benign control comes
# from a non-victim workstation capture (documented caveat, mirrors CIC's).
CSE_DATA_DIR = "/home/resbears/Downloads/data/cicresearch.ca/cse-cic-ids2018/wire_tier_extract"

# class -> (day-file glob, protocol filter, human note). Day-level labels are the
# capture-day's dominant activity (CIC-IDS-2017 schedule); a full per-flow CSV
# label-join is NOT performed (see caveats). The tier-3 validity claim rests on
# PROTOCOL STRUCTURE, which the parser determines exactly, so the protocol bucket
# is exact even where the fine attack label is a day-level approximation.
CLASS_SPECS = [
    # name,           day glob,   protocol, short-flow?, note
    ("benign_tcp",    "*Monday*",   "tcp", False, "benign control, established TCP"),
    ("benign_udp",    "*Monday*",   "udp", False, "benign control, UDP (DNS/etc.) -- UDP-based class"),
    ("portscan_tcp",  "*Friday*",   "tcp", True,  "Friday (PortScan+DDoS): short TCP scan-like flows"),
    ("bruteforce_tcp","*Tuesday*",  "tcp", False, "Tuesday (FTP/SSH-Patator brute-force): TCP"),
    ("benign_icmp",   "*Monday*",   "icmp", False, "benign control, ICMP (opportunistic)"),
]

# CSE-CIC-IDS2018 spec: explicit extracted member FILENAMES (not globs -- CSE
# captures are per-host with no day-glob structure). Same 5-tuple / protocol
# labeling rule as CIC. Attack-class members were preflight-verified to contain
# the external AWS attacker subnet's traffic in the first 200k packets
# (bruteforce: 18.221.x.x FTP/SSH-Patator; dos: 13.59.x.x DoS victim). benign_*
# come from a non-victim workstation capture (CSE has no benign-only day).
# benign_icmp and a ddos_udp class were evaluated at preflight and DROPPED: the
# workstation capture has no ICMP, and the available Wed-21 UDP victim capture
# held only internet-background scanner UDP (SIP/NTP/DNS probes), not a clean
# LOIC-UDP flood (that flood targeted a different host in a later capture phase),
# so neither could be honestly labeled.
CSE_CLASS_SPECS = [
    # name,            member filename,                              protocol, short?, note
    ("benign_tcp",     "wed14_benign_workstation_172.31.64.17.pcap", "tcp", False,
     "benign control, established TCP (Wed-14-02 non-victim workstation 172.31.64.17)"),
    ("benign_udp",     "wed14_benign_workstation_172.31.64.17.pcap", "udp", False,
     "benign control, UDP (DNS/NetBIOS) -- same non-victim workstation capture"),
    ("bruteforce_tcp", "wed14_bruteforce_victim_UCAP172.31.69.25.pcap", "tcp", False,
     "Wed-14-02 FTP-/SSH-Patator brute-force victim (172.31.69.25); attacker subnet 18.221.x.x present"),
    ("dos_tcp",        "fri16_dos_victim_first300k.pcap", "tcp", False,
     "Fri-16-02 DoS victim (172.31.69.25, first 300k pkts, pcapng->pcap); attacker subnet 13.59.x.x present"),
]


@dataclass
class SeedFlow:
    """A ParsedFlow plus the addressing needed to serialize it with scapy."""
    flow: ParsedFlow
    src: str
    dst: str
    sport: int
    dport: int


def _parsed_packet_from_raw(inner, LK, timestamp):
    """Replicate PcapParser's per-packet field extraction (kept local so the
    experiment touches no shared pipeline code) and also return the 5-tuple."""
    if not inner.has_layer(LK.Ipv4):
        return None
    ip_ttl = int(inner.getfieldval(LK.Ipv4, "ttl"))
    ip_tos = int(inner.getfieldval(LK.Ipv4, "tos"))
    ip_total_length = int(inner.getfieldval(LK.Ipv4, "len"))
    ip_flags = int(inner.getfieldval(LK.Ipv4, "flags"))
    src = str(inner.getfieldval(LK.Ipv4, "src"))
    dst = str(inner.getfieldval(LK.Ipv4, "dst"))

    tcp_fields = dict(tcp_window_size=None, tcp_flags=None, tcp_seq=None,
                      tcp_ack=None, tcp_urgent_ptr=None)
    udp_length = icmp_type = icmp_code = None
    sport = dport = 0
    payload_size = 0

    if inner.has_layer(LK.Tcp):
        protocol = "tcp"
        tcp_fields = dict(
            tcp_window_size=int(inner.getfieldval(LK.Tcp, "window")),
            tcp_flags=int(inner.getfieldval(LK.Tcp, "flags")),
            tcp_seq=int(inner.getfieldval(LK.Tcp, "seq")),
            tcp_ack=int(inner.getfieldval(LK.Tcp, "ack")),
            tcp_urgent_ptr=int(inner.getfieldval(LK.Tcp, "urgptr")),
        )
        sport = int(inner.getfieldval(LK.Tcp, "sport"))
        dport = int(inner.getfieldval(LK.Tcp, "dport"))
        payload_size = max(0, ip_total_length - 40)
    elif inner.has_layer(LK.Udp):
        protocol = "udp"
        udp_length = int(inner.getfieldval(LK.Udp, "len"))
        sport = int(inner.getfieldval(LK.Udp, "sport"))
        dport = int(inner.getfieldval(LK.Udp, "dport"))
        payload_size = max(0, udp_length - 8)
    elif inner.has_layer(LK.Icmp):
        protocol = "icmp"
        icmp_type = int(inner.getfieldval(LK.Icmp, "type"))
        icmp_code = int(inner.getfieldval(LK.Icmp, "code"))
        payload_size = max(0, ip_total_length - 28)
    else:
        return None

    pkt = ParsedPacket(
        raw_packet=None,  # not needed: perturbation/enforcement/checking use scalar fields only
        protocol=protocol,
        ip_ttl=ip_ttl, ip_tos=ip_tos, ip_total_length=ip_total_length, ip_flags=ip_flags,
        **tcp_fields, udp_length=udp_length, icmp_type=icmp_type, icmp_code=icmp_code,
        timestamp=timestamp, payload_size=payload_size,
    )
    return pkt, src, dst, sport, dport


def load_seed_flows(pcap_path, protocol, max_packets, min_pkts_per_flow,
                    max_pkts_per_flow, max_flows, short_only):
    """Bounded flow loader: read first max_packets packets, group by normalized
    5-tuple, keep flows of the requested protocol, return up to max_flows."""
    import stackforge as sf
    LK = sf.LayerKind

    raw = sf.rdpcap(pcap_path, count=max_packets)
    groups = defaultdict(list)  # key -> list[(ParsedPacket, src,dst,sport,dport)]
    for pp in raw:
        try:
            ts = float(pp.time)
        except (ValueError, TypeError, AttributeError):
            ts = 0.0
        conv = _parsed_packet_from_raw(pp.packet, LK, ts)
        if conv is None:
            continue
        pkt, src, dst, sport, dport = conv
        if pkt.protocol != protocol:
            continue
        # normalize direction so both halves of a bidirectional flow group together
        a, b = (src, sport), (dst, dport)
        key = (min(a, b), max(a, b), protocol)
        groups[key].append(conv)

    seeds = []
    for key, members in groups.items():
        if len(members) < min_pkts_per_flow:
            continue
        is_short = len(members) <= 3
        if short_only and not is_short:
            continue
        members.sort(key=lambda c: c[0].timestamp)
        members = members[:max_pkts_per_flow]
        pkts = [c[0] for c in members]
        first = members[0]
        _, src, dst, sport, dport = first
        flow = ParsedFlow(
            packets=pkts, protocol=protocol,
            flow_key=(src, dst, sport, dport, protocol), pcap_path=None,
        )
        seeds.append(SeedFlow(flow=flow, src=src, dst=dst, sport=sport, dport=dport))
        if len(seeds) >= max_flows:
            break
    return seeds


# ---------------------------------------------------------------------------
# External validator: serialize a perturbed flow to a real .pcap with scapy and
# re-parse it. scapy raises ValueError at build time for out-of-range fields, so
# an unenforceable (STD) perturbation fails here independently of SemanticChecker.
# ---------------------------------------------------------------------------
_SCAPY_ERRORS = None


def _scapy_mods():
    global _SCAPY_ERRORS
    from scapy.all import IP, TCP, UDP, ICMP, Ether, Raw, wrpcap, rdpcap
    import scapy.error as se
    _SCAPY_ERRORS = (struct.error, ValueError, OverflowError, TypeError,
                     OSError, se.Scapy_Exception)
    return IP, TCP, UDP, ICMP, Ether, Raw, wrpcap, rdpcap


_ETH = dict(src="02:00:00:00:00:01", dst="02:00:00:00:00:02")


def _build_flow_pkts(flow: ParsedFlow, seed: SeedFlow, mods, empty_payload: bool):
    """Serialize a flow's packets to scapy packets sharing identical L2-L4 header
    construction. Returns (scapy_pkts, intended) where intended holds the header
    values to verify on round-trip. May raise one of _SCAPY_ERRORS on an
    out-of-range field (that is a genuine invalidity signal). Returns None if the
    flow contains an unknown protocol.

    empty_payload=True drops the (never-validated) transport payload so tshark's
    dissection is scoped to the L2-L4 header structure and application-layer
    dissectors cannot misfire on synthetic zero payloads. The header bytes are
    identical either way.
    """
    IP, TCP, UDP, ICMP, Ether, Raw, wrpcap, rdpcap = mods
    scapy_pkts = []
    intended = []
    for p in flow.packets:
        ip = IP(src=seed.src, dst=seed.dst, ttl=p.ip_ttl, tos=p.ip_tos,
                flags=int(p.ip_flags))
        if empty_payload:
            payload = Raw(b"")
        else:
            payload = Raw(b"\x00" * int(p.payload_size)) if p.payload_size else Raw(b"")
        if p.protocol == "tcp":
            l4 = TCP(sport=seed.sport, dport=seed.dport, seq=int(p.tcp_seq),
                     ack=int(p.tcp_ack), flags=int(p.tcp_flags),
                     window=int(p.tcp_window_size), urgptr=int(p.tcp_urgent_ptr))
            intended.append(("tcp", p.ip_ttl, p.ip_tos, p.tcp_seq & 0xFFFFFFFF,
                             p.tcp_ack & 0xFFFFFFFF, int(p.tcp_flags) & 0x1FF,
                             p.tcp_window_size))
        elif p.protocol == "udp":
            l4 = UDP(sport=seed.sport, dport=seed.dport)
            intended.append(("udp", p.ip_ttl, p.ip_tos, seed.sport, seed.dport))
        elif p.protocol == "icmp":
            l4 = ICMP(type=int(p.icmp_type), code=int(p.icmp_code))
            intended.append(("icmp", p.ip_ttl, p.ip_tos, int(p.icmp_type),
                             int(p.icmp_code)))
        else:
            return None
        scapy_pkts.append(Ether(**_ETH) / ip / l4 / payload)
    return scapy_pkts, intended


def external_pass(flow: ParsedFlow, seed: SeedFlow, mods, tmp_path) -> bool:
    """True iff every packet in the flow serializes to valid wire bytes AND
    re-parses back to the intended header values (round-trip fidelity)."""
    IP, TCP, UDP, ICMP, Ether, Raw, wrpcap, rdpcap = mods
    try:
        built = _build_flow_pkts(flow, seed, mods, empty_payload=False)
        if built is None:
            return False
        scapy_pkts, intended = built
        wrpcap(tmp_path, scapy_pkts)
        rd = rdpcap(tmp_path)
    except _SCAPY_ERRORS:
        return False

    if len(rd) != len(scapy_pkts):
        return False
    # round-trip fidelity: decoded header fields must match what we intended
    try:
        for dec, want in zip(rd, intended):
            if not dec.haslayer(IP):
                return False
            if dec[IP].ttl != want[1] or dec[IP].tos != want[2]:
                return False
            kind = want[0]
            if kind == "tcp":
                if not dec.haslayer(TCP):
                    return False
                t = dec[TCP]
                if (t.seq != want[3] or t.ack != want[4]
                        or (int(t.flags) & 0x1FF) != want[5] or t.window != want[6]):
                    return False
            elif kind == "udp":
                if not dec.haslayer(UDP):
                    return False
                u = dec[UDP]
                if u.sport != want[3] or u.dport != want[4]:
                    return False
            elif kind == "icmp":
                if not dec.haslayer(ICMP):
                    return False
                ic = dec[ICMP]
                if int(ic.type) != want[3] or int(ic.code) != want[4]:
                    return False
    except (AttributeError, IndexError, struct.error):
        return False
    return True


def _tshark_validate_batch(batch_pkts, spans, mods, tshark_env, tmp_path):
    """GOLD-STANDARD tshark validation of a batch of flows.

    batch_pkts : flat list of scapy packets (empty-payload) for all flows whose
                 headers serialized; spans preserves the flow boundaries.
    spans      : list, one entry per attempted flow, of (n_pkts, l4_list) where
                 n_pkts==0 (l4_list None) means the flow failed to serialize
                 (out-of-range header) and is tshark-INVALID by definition.

    A flow is tshark-valid iff ALL its packets are tshark-valid (see
    tshark_validator.packet_valid). Returns (n_valid_flows, reason_counts).
    """
    from collections import Counter
    IP, TCP, UDP, ICMP, Ether, Raw, wrpcap, rdpcap = mods
    reasons = Counter()
    if not batch_pkts:
        # every flow failed to serialize
        reasons["serialize_fail"] += sum(1 for n, _ in spans if n == 0)
        return 0, dict(reasons)

    wrpcap(tmp_path, batch_pkts)
    recs = tv.dissect_pcap(tmp_path, tshark_env)
    if len(recs) != len(batch_pkts):
        # defensive: frame/packet count mismatch -> cannot map; count all invalid
        reasons["frame_count_mismatch"] += 1
        return 0, dict(reasons)

    n_valid = 0
    idx = 0
    for n_pkts, l4_list in spans:
        if n_pkts == 0:
            reasons["serialize_fail"] += 1
            continue
        frames = recs[idx:idx + n_pkts]
        idx += n_pkts
        flow_ok = True
        for rec, l4 in zip(frames, l4_list):
            ok, reason = tv.packet_valid(rec, l4)
            if not ok:
                flow_ok = False
                reasons[reason.split(":")[0]] += 1
                break
        if flow_ok:
            n_valid += 1
    return n_valid, dict(reasons)


def perturb_std(seed: SeedFlow, perturbator: PacketPerturbator, sigma: float) -> ParsedFlow:
    """STD arm: raw Gaussian per-packet perturbation, NO enforcement."""
    pkts = [perturbator.perturb(p, sigma, num_samples=1)[0] for p in seed.flow.packets]
    return ParsedFlow(packets=pkts, protocol=seed.flow.protocol,
                      flow_key=seed.flow.flow_key, pcap_path=None)


def run_class(name, seeds, checker, std_pert, flow_pert, scapy_mods, tmp_path,
              sigma, num_attempts, validator, tshark_env, tshark_tmp):
    """Return per-arm first-pass in-house + external (scapy/tshark) rates and PA
    overhead. validator selects which external parser(s) to run."""
    do_scapy = validator in ("scapy", "both")
    do_tshark = validator in ("tshark", "both")
    res = {"class": name, "n_seed_flows": len(seeds),
           "n_attempts_per_arm": num_attempts, "sigma": sigma}
    for arm in ("std", "pa"):
        inhouse = ext = 0
        attempts_to_first_accept = []
        cur_attempts = 0
        tsh_batch = []       # flat scapy packets for tshark (empty payload)
        tsh_spans = []       # per-attempt (n_pkts, l4_list) preserving boundaries
        for i in range(num_attempts):
            seed = seeds[i % len(seeds)]
            if arm == "std":
                flow = perturb_std(seed, std_pert, sigma)
            else:
                flow = flow_pert.perturb(seed.flow, sigma, num_samples=1)[0]
            ok_in = checker.check_flow(flow)
            cur_attempts += 1
            if ok_in:
                inhouse += 1
                attempts_to_first_accept.append(cur_attempts)
                cur_attempts = 0
            if do_scapy and external_pass(flow, seed, scapy_mods, tmp_path):
                ext += 1
            if do_tshark:
                built = None
                ok_build = True
                try:
                    built = _build_flow_pkts(flow, seed, scapy_mods,
                                             empty_payload=True)
                    if built is not None:
                        # force serialization now so an out-of-range field raises
                        # here (per-flow) instead of crashing the whole batch write
                        for pk in built[0]:
                            bytes(pk)
                except _SCAPY_ERRORS:
                    ok_build = False  # out-of-range header -> serialize_fail
                if not ok_build or built is None:
                    tsh_spans.append((0, None))
                else:
                    pkts, intended = built
                    l4_list = [t[0] for t in intended]
                    tsh_spans.append((len(pkts), l4_list))
                    tsh_batch.extend(pkts)
        inhouse_rate = inhouse / num_attempts
        arm_res = {
            "inhouse_first_pass_rate": round(inhouse_rate, 4),
            "inhouse_passes": inhouse,
            # rejection overhead: expected perturbation attempts per accepted flow
            "attempts_per_accepted": (round(1.0 / inhouse_rate, 3)
                                      if inhouse_rate > 0 else None),
            "mean_attempts_to_accept": (round(float(np.mean(attempts_to_first_accept)), 3)
                                        if attempts_to_first_accept else None),
        }
        if do_scapy:
            arm_res["external_first_pass_rate"] = round(ext / num_attempts, 4)
            arm_res["external_passes"] = ext
        if do_tshark:
            n_valid, reasons = _tshark_validate_batch(
                tsh_batch, tsh_spans, scapy_mods, tshark_env, tshark_tmp)
            arm_res["tshark_first_pass_rate"] = round(n_valid / num_attempts, 4)
            arm_res["tshark_passes"] = n_valid
            arm_res["tshark_invalid_reasons"] = reasons
        res[arm] = arm_res
    return res


def resolve_specs(dataset, data_dir):
    """Yield (name, pcap_path_or_None, proto, short_only, note) for a dataset.

    CIC uses day-globs under data_dir; CSE uses explicit extracted member
    filenames under data_dir. pcap_path is None if the member/day is absent
    (caller skips gracefully).
    """
    if dataset == "cic":
        for name, day_glob, proto, short_only, note in CLASS_SPECS:
            matches = glob.glob(os.path.join(data_dir, day_glob + "*pcap"))
            matches = [m for m in matches if m.endswith(".pcap")]
            yield name, (matches[0] if matches else None), proto, short_only, note
    elif dataset == "cse":
        for name, fname, proto, short_only, note in CSE_CLASS_SPECS:
            path = os.path.join(data_dir, fname)
            yield name, (path if os.path.exists(path) else None), proto, short_only, note
    else:
        raise ValueError(f"unknown dataset {dataset!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("cic", "cse"), default="cic",
                    help="which benchmark's raw PCAPs to run the wire tier on")
    ap.add_argument("--data-dir", default=None,
                    help="override the dataset's PCAP directory (default: the "
                         "dataset's built-in absolute path)")
    ap.add_argument("--max-packets", type=int, default=200000,
                    help="cap packets read per PCAP (bounds work; never parse whole file)")
    ap.add_argument("--max-flows", type=int, default=40, help="seed flows per class")
    ap.add_argument("--min-pkts-per-flow", type=int, default=2)
    ap.add_argument("--max-pkts-per-flow", type=int, default=8)
    ap.add_argument("--num-attempts", type=int, default=1000,
                    help="perturbation attempts per class per arm")
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--validator", choices=("scapy", "tshark", "both"),
                    default="both",
                    help="external validator(s): scapy re-parse, tshark "
                         "(gold-standard Wireshark dissector), or both")
    ap.add_argument("--out", default=os.environ.get(
        "PA_EXP1_RESULTS_ROOT", "experiments/1/results") + "/validity_protocol")
    args = ap.parse_args()

    dataset_label = {"cic": "CIC-IDS-2017", "cse": "CSE-CIC-IDS2018"}[args.dataset]
    data_dir = args.data_dir or {"cic": CIC_DATA_DIR, "cse": CSE_DATA_DIR}[args.dataset]

    np.random.seed(args.seed)
    scapy_mods = _scapy_mods()

    # Probe tshark; degrade gracefully to scapy-only if it was requested but is
    # unavailable, so the default run still works on a tshark-less host.
    tshark_ok, tshark_ver = tv.probe()
    validator = args.validator
    if validator in ("tshark", "both") and not tshark_ok:
        print("[warn] tshark requested but not available; "
              "falling back to scapy-only external validation.")
        validator = "scapy"
    tshark_env = tv.build_tshark_env() if tshark_ok else None
    tshark_bin = tv._tshark_bin(tshark_env) if tshark_ok else None
    tshark_home_install = tv._home_install_bin() is not None
    tshark_tmp = os.path.join(tempfile.gettempdir(),
                              f"pa_xai_tshark_{os.getpid()}.pcap")
    print(f"[dataset] {dataset_label}  data_dir={data_dir}")
    print(f"[validator] {validator}"
          + (f"  (tshark: {tshark_ver} @ {tshark_bin})"
             if tshark_ok else "  (tshark: unavailable -- scapy-only)"))
    checker = SemanticChecker()
    pkt_pert = PacketPerturbator()
    pkt_enf = PacketConstraintEnforcer()
    flow_enf = FlowConstraintEnforcer(pkt_enf)
    flow_pert = FlowPerturbator(pkt_pert, flow_enf)

    tmp_path = os.path.join(tempfile.gettempdir(), f"pa_xai_extval_{os.getpid()}.pcap")

    os.makedirs(args.out, exist_ok=True)
    partial_path = os.path.join(args.out, f".partial_{args.dataset}.json")

    t0 = time.time()
    results = []
    for name, pcap, proto, short_only, note in resolve_specs(args.dataset, data_dir):
        if pcap is None:
            print(f"[skip] {name}: no pcap found under {data_dir}")
            continue
        print(f"[load] {name}: {os.path.basename(pcap)} proto={proto} "
              f"short_only={short_only}")
        seeds = load_seed_flows(
            pcap, proto, args.max_packets, args.min_pkts_per_flow,
            args.max_pkts_per_flow, args.max_flows, short_only)
        if not seeds:
            print(f"[skip] {name}: no {proto} flows with >= {args.min_pkts_per_flow} pkts "
                  f"in first {args.max_packets} packets")
            continue
        r = run_class(name, seeds, checker, pkt_pert, flow_pert, scapy_mods,
                      tmp_path, args.sigma, args.num_attempts, validator,
                      tshark_env, tshark_tmp)
        r["note"] = note
        r["pcap"] = os.path.basename(pcap)
        results.append(r)
        # cheap crash insurance: dump accumulating results after each class
        with open(partial_path, "w") as f:
            json.dump(results, f, indent=2)

        def _ext(d):
            parts = []
            if "external_first_pass_rate" in d:
                parts.append(f"scapy={d['external_first_pass_rate']:.3f}")
            if "tshark_first_pass_rate" in d:
                parts.append(f"tshark={d['tshark_first_pass_rate']:.3f}")
            return " ".join(parts)
        s, p = r["std"], r["pa"]
        print(f"   STD in-house={s['inhouse_first_pass_rate']:.3f} {_ext(s)}  |  "
              f"PA in-house={p['inhouse_first_pass_rate']:.3f} {_ext(p)} "
              f"(x{p['attempts_per_accepted']} attempts/accept)")
        if "tshark_invalid_reasons" in p and p["tshark_invalid_reasons"]:
            print(f"     PA tshark-invalid reasons: {p['tshark_invalid_reasons']}")

    for pth in (tmp_path, tshark_tmp):
        if os.path.exists(pth):
            os.remove(pth)

    if tshark_ok and tshark_home_install:
        tshark_note = ("tshark (Wireshark) is a no-root local install under "
                       "$HOME/opt/tshark; env (PATH/LD_LIBRARY_PATH/"
                       "WIRESHARK_DATA_DIR/WIRESHARK_PLUGIN_DIR) exported into "
                       "the tshark subprocess for correct dissection.")
    elif tshark_ok:
        tshark_note = (f"system tshark on PATH ({tshark_bin}); a plain os.environ "
                       "is used (a distro tshark resolves its own data/plugin "
                       "dirs, so no WIRESHARK_* overrides are needed).")
    else:
        tshark_note = ("tshark not available on this host; scapy-only external "
                       "re-parse used (gold-standard column ABSENT -- results are "
                       "NOT comparable to a tshark run).")

    labeling_caveat = {
        "cic": ("Day-level dominant-activity labels + exact protocol bucket; NO "
                "per-flow CSV label join. Benign classes come from Monday "
                "(benign day)."),
        "cse": ("Per-host capture members + exact protocol bucket; NO per-flow "
                "CSV label join. CSE has NO benign-only day, so benign_* come "
                "from a NON-VICTIM workstation capture (Wed-14-02 172.31.64.17); "
                "attack classes come from victim-host captures during the attack "
                "window, preflight-verified to contain the external AWS attacker "
                "subnet's traffic (bruteforce 18.221.x.x, dos 13.59.x.x). The "
                "per-host structure makes the day-level approximation TIGHTER "
                "than CIC's. As with CIC, the tier-3 validity claim rests on "
                "protocol structure, which the parser determines exactly."),
    }[args.dataset]

    payload = {
        "experiment": "D1.3 protocol-tier (tier-3) validity rate",
        "dataset": dataset_label,
        "labeling_caveat": labeling_caveat,
        "tool_availability": {
            "scapy": True, "scapy_version": __import__("scapy").__version__,
            "tshark": bool(tshark_ok),
            "tshark_version": tshark_ver,
            "tshark_bin": tshark_bin,
            "tshark_home_install": tshark_home_install,
            "validator_used": validator,
            "tshark_note": tshark_note,
            "external_parser": "scapy (header round-trip) + tshark (Wireshark "
                               "gold-standard dissector); both third-party and "
                               "independent of SemanticChecker and the stackforge "
                               "pipeline parser",
            "tshark_validity_rule": (
                "packet VALID iff (a) expected L4 token in frame.protocols, "
                "(b) _ws.malformed.expert empty, (c) no expert-info at ERROR "
                "severity (>=0x00800000). Serialized with empty transport payload "
                "so app-layer dissectors do not misfire on synthetic zero payloads; "
                "L2-L4 header bytes identical to scapy pcap. WARN/CHAT notes (e.g. "
                "SYN note, tcp.analysis out-of-order) do NOT invalidate. A flow is "
                "valid iff all its packets are."),
        },
        "scope": "Validates PCAP-pipeline TIER-3 (protocol-parser) validity of "
                 "perturbations. Does NOT concern the tabular PA-LIME variants, "
                 "which remain TIER-1 validity.",
        "method": "First-pass acceptance (perturb seed flow ONCE, count first-try "
                  "passes / attempts); NOT the pipeline's rejection-sampled output "
                  "(which is 100%-valid by construction).",
        "params": vars(args),
        "runtime_sec": round(time.time() - t0, 1),
        "results": results,
    }
    os.makedirs(args.out, exist_ok=True)
    # CSE writes dataset-suffixed files; CIC keeps the historical names so nothing
    # downstream (compute_cis, paper transcription) breaks. Append-never-overwrite:
    # the CIC run of record is backed up separately before any re-run.
    suffix = "" if args.dataset == "cic" else f"_{args.dataset}"
    json_path = os.path.join(args.out, f"validity_protocol_results{suffix}.json")
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[write] {json_path}")

    md_path = os.path.join(args.out, f"validity_protocol_table{suffix}.md")
    _write_markdown(payload, md_path)
    print(f"[write] {md_path}")

    # success: drop the per-class checkpoint
    if os.path.exists(partial_path):
        os.remove(partial_path)


def _fmt(d, key):
    return f"{d[key]:.3f}" if key in d else "--"


def _write_markdown(payload, path):
    lines = []
    lines.append(f"# D1.3 Protocol-Tier (Tier-3) Validity Rate -- {payload['dataset']}\n")
    if payload.get("labeling_caveat"):
        lines.append(f"\n**Labeling caveat.** {payload['labeling_caveat']}\n")
    ta = payload["tool_availability"]
    lines.append(f"External parsers: **{ta['external_parser']}** "
                 f"(scapy {ta['scapy_version']}"
                 + (f", {ta['tshark_version']}" if ta.get("tshark") else "")
                 + f"). Validator used: **{ta['validator_used']}**.\n")
    lines.append(f"\ntshark available: **{ta['tshark']}** -- {ta['tshark_note']}\n")
    if ta.get("tshark"):
        lines.append(f"\n**tshark validity rule.** {ta['tshark_validity_rule']}\n")
    lines.append(f"\n{payload['scope']}\n")
    lines.append(f"\n{payload['method']}\n")
    p = payload["params"]
    lines.append(f"\nParams: sigma={p['sigma']}, {p['num_attempts']} attempts/arm/class, "
                 f"<= {p['max_flows']} seed flows/class, first {p['max_packets']} "
                 f"packets/PCAP read.\n")
    lines.append("\n## First-pass acceptance: STD (no enforcement) vs PA (enforced)\n")
    lines.append("\n| Class | Proto | Seeds | STD in-house | STD scapy | STD tshark | "
                 "PA in-house | PA scapy | PA tshark | PA attempts/accept |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in payload["results"]:
        proto = r["class"].split("_")[-1]
        s, pa = r["std"], r["pa"]
        lines.append(
            f"| {r['class']} | {proto} | {r['n_seed_flows']} | "
            f"{_fmt(s,'inhouse_first_pass_rate')} | {_fmt(s,'external_first_pass_rate')} | "
            f"{_fmt(s,'tshark_first_pass_rate')} | "
            f"{_fmt(pa,'inhouse_first_pass_rate')} | {_fmt(pa,'external_first_pass_rate')} | "
            f"{_fmt(pa,'tshark_first_pass_rate')} | "
            f"{pa['attempts_per_accepted']} |")
    lines.append("\n**Reading the table.** *in-house* = SemanticChecker.check_flow; "
                 "*scapy* = scapy serialize+re-parse (header round-trip); *tshark* = "
                 "Wireshark gold-standard dissector (no malformed/error, expected L4 "
                 "present). STD = raw Gaussian, no enforcement; PA = same perturbation "
                 "+ constraint enforcers. *PA attempts/accept* = expected perturbation "
                 "attempts per accepted flow (rejection overhead); ~1.0 means the "
                 "enforcer produces a valid flow almost every time.\n")
    # honest reporting of any PA packets tshark flagged (enforcer-gap evidence)
    gap_lines = []
    for r in payload["results"]:
        reasons = r["pa"].get("tshark_invalid_reasons") or {}
        nonzero = {k: v for k, v in reasons.items() if v}
        if nonzero:
            gap_lines.append(f"- `{r['class']}`: {nonzero}")
    if gap_lines:
        lines.append("\n## PA flows tshark marked invalid (enforcer-gap audit)\n")
        lines.append("\nBreakdown of why any PA (enforced) flow failed the tshark "
                     "gold-standard check. `serialize_fail` = an enforced header was "
                     "still out-of-range at scapy build; `malformed`/`expert_error` = "
                     "tshark structural malformation; `missing_l4` = transport layer "
                     "did not dissect.\n")
        lines.extend(gap_lines)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
