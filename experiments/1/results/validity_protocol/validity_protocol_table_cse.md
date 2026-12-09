# D1.3 Protocol-Tier (Tier-3) Validity Rate -- CSE-CIC-IDS2018


**Labeling caveat.** Per-host capture members + exact protocol bucket; NO per-flow CSV label join. CSE has NO benign-only day, so benign_* come from a NON-VICTIM workstation capture (Wed-14-02 172.31.64.17); attack classes come from victim-host captures during the attack window, preflight-verified to contain the external AWS attacker subnet's traffic (bruteforce 18.221.x.x, dos 13.59.x.x). The per-host structure makes the day-level approximation TIGHTER than CIC's. As with CIC, the tier-3 validity claim rests on protocol structure, which the parser determines exactly.

External parsers: **scapy (header round-trip) + tshark (Wireshark gold-standard dissector); both third-party and independent of SemanticChecker and the stackforge pipeline parser** (scapy 2.7.0, TShark (Wireshark) 3.6.2 (Git v3.6.2 packaged as 3.6.2-2ubuntu0.1~esm1)). Validator used: **both**.


tshark available: **True** -- system tshark on PATH (/usr/bin/tshark); a plain os.environ is used (a distro tshark resolves its own data/plugin dirs, so no WIRESHARK_* overrides are needed).


**tshark validity rule.** packet VALID iff (a) expected L4 token in frame.protocols, (b) _ws.malformed.expert empty, (c) no expert-info at ERROR severity (>=0x00800000). Serialized with empty transport payload so app-layer dissectors do not misfire on synthetic zero payloads; L2-L4 header bytes identical to scapy pcap. WARN/CHAT notes (e.g. SYN note, tcp.analysis out-of-order) do NOT invalidate. A flow is valid iff all its packets are.


Validates PCAP-pipeline TIER-3 (protocol-parser) validity of perturbations. Does NOT concern the tabular PA-LIME variants, which remain TIER-1 validity.


First-pass acceptance (perturb seed flow ONCE, count first-try passes / attempts); NOT the pipeline's rejection-sampled output (which is 100%-valid by construction).


Params: sigma=1.0, 2000 attempts/arm/class, <= 40 seed flows/class, first 200000 packets/PCAP read.


## First-pass acceptance: STD (no enforcement) vs PA (enforced)


| Class | Proto | Seeds | STD in-house | STD scapy | STD tshark | PA in-house | PA scapy | PA tshark | PA attempts/accept |
|---|---|---|---|---|---|---|---|---|---|
| benign_tcp | tcp | 40 | 0.014 | 0.019 | 0.003 | 1.000 | 1.000 | 1.000 | 1.0 |
| benign_udp | udp | 40 | 0.866 | 0.335 | 0.072 | 1.000 | 1.000 | 1.000 | 1.0 |
| bruteforce_tcp | tcp | 40 | 0.015 | 0.009 | 0.001 | 1.000 | 1.000 | 1.000 | 1.0 |
| dos_tcp | tcp | 40 | 0.025 | 0.017 | 0.002 | 1.000 | 1.000 | 1.000 | 1.0 |

**Reading the table.** *in-house* = SemanticChecker.check_flow; *scapy* = scapy serialize+re-parse (header round-trip); *tshark* = Wireshark gold-standard dissector (no malformed/error, expected L4 present). STD = raw Gaussian, no enforcement; PA = same perturbation + constraint enforcers. *PA attempts/accept* = expected perturbation attempts per accepted flow (rejection overhead); ~1.0 means the enforcer produces a valid flow almost every time.

