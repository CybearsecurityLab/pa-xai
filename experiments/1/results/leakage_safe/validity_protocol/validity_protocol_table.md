# D1.3 Protocol-Tier (Tier-3) Validity Rate -- CIC-IDS-2017


**Labeling caveat.** Day-level dominant-activity labels + exact protocol bucket; NO per-flow CSV label join. Benign classes come from Monday (benign day).

External parsers: **scapy (header round-trip) + tshark (Wireshark gold-standard dissector); both third-party and independent of SemanticChecker and the stackforge pipeline parser** (scapy 2.7.0, TShark (Wireshark) 3.6.2 (Git v3.6.2 packaged as 3.6.2-2ubuntu0.1~esm1)). Validator used: **both**.


tshark available: **True** -- system tshark on PATH (/usr/bin/tshark); a plain os.environ is used (a distro tshark resolves its own data/plugin dirs, so no WIRESHARK_* overrides are needed).


**tshark validity rule.** packet VALID iff (a) expected L4 token in frame.protocols, (b) _ws.malformed.expert empty, (c) no expert-info at ERROR severity (>=0x00800000). Serialized with empty transport payload so app-layer dissectors do not misfire on synthetic zero payloads; L2-L4 header bytes identical to scapy pcap. WARN/CHAT notes (e.g. SYN note, tcp.analysis out-of-order) do NOT invalidate. A flow is valid iff all its packets are.


Validates PCAP-pipeline TIER-3 (protocol-parser) validity of perturbations. Does NOT concern the tabular PA-LIME variants, which remain TIER-1 validity.


First-pass acceptance (perturb seed flow ONCE, count first-try passes / attempts); NOT the pipeline's rejection-sampled output (which is 100%-valid by construction).


Params: sigma=1.0, 1000 attempts/arm/class, <= 40 seed flows/class, first 200000 packets/PCAP read.


## First-pass acceptance: STD (no enforcement) vs PA (enforced)


| Class | Proto | Seeds | STD in-house | STD scapy | STD tshark | PA in-house | PA scapy | PA tshark | PA attempts/accept |
|---|---|---|---|---|---|---|---|---|---|
| benign_tcp | tcp | 40 | 0.002 | 0.005 | 0.000 | 1.000 | 1.000 | 1.000 | 1.0 |
| benign_udp | udp | 40 | 0.789 | 0.157 | 0.007 | 1.000 | 1.000 | 1.000 | 1.0 |
| portscan_tcp | tcp | 34 | 0.025 | 0.031 | 0.003 | 1.000 | 1.000 | 1.000 | 1.0 |
| bruteforce_tcp | tcp | 40 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.0 |
| benign_icmp | icmp | 1 | 0.000 | 0.100 | 0.000 | 1.000 | 1.000 | 0.957 | 1.0 |

**Reading the table.** *in-house* = SemanticChecker.check_flow; *scapy* = scapy serialize+re-parse (header round-trip); *tshark* = Wireshark gold-standard dissector (no malformed/error, expected L4 present). STD = raw Gaussian, no enforcement; PA = same perturbation + constraint enforcers. *PA attempts/accept* = expected perturbation attempts per accepted flow (rejection overhead); ~1.0 means the enforcer produces a valid flow almost every time.


## PA flows tshark marked invalid (enforcer-gap audit)


Breakdown of why any PA (enforced) flow failed the tshark gold-standard check. `serialize_fail` = an enforced header was still out-of-range at scapy build; `malformed`/`expert_error` = tshark structural malformation; `missing_l4` = transport layer did not dissect.

- `benign_icmp`: {'malformed': 43}
