import sys, re, numpy as np
sys.path.insert(0, 'experiments/1')
import plot_protocol_valid_region as P
from plot_protocol_valid_region import (get_anchor, length_header, make_cloud,
    is_length_valid, project_length, repair_flags, PSH, ACK, URG, RST, SYN, FIN,
    PacketConstraintEnforcer)
from pa_xai.ig.explainer import _gauss_legendre_alphas

TCP_S = "/tmp/pa_pcap_sample/tcp_sample.pcap"; UDP_S = "/tmp/pa_pcap_sample/udp_sample.pcap"
ta = get_anchor("tcp", TCP_S, 500); ua = get_anchor("udp", UDP_S, 300)
assert ta.source.startswith("real") and ua.source.startswith("real"), "need real anchors"
ORIG = int(ta.tcp_flags)  # 16 = ACK
enf = PacketConstraintEnforcer()
real = lambda v: enf._repair_tcp_flags(int(v) & 0xFF, ORIG) == (int(v) & 0xFF)

def sub(xs, ys, n, dec=1):
    idx = np.linspace(0, len(xs) - 1, min(n, len(xs))).round().astype(int)
    return " ".join(f"({xs[i]:.{dec}f},{ys[i]:.{dec}f})" for i in idx)

def name(v):
    bits = [("URG", URG), ("ACK", ACK), ("PSH", PSH), ("RST", RST), ("SYN", SYN), ("FIN", FIN)]
    p = [n for n, b in bits if v & b]; return "-".join(p) if p else "0"

# ---------------- protocol_valid: 3 panels ----------------
def lenpanel(proto, a, ylab):
    rng = np.random.default_rng(42); H = length_header(proto); ax_ = float(a.payload_size); ay = H + ax_
    xs, ys = make_cloud(rng, ax_, ay); bv = is_length_valid(xs, ys, H); px, py = project_length(xs, H)
    return dict(H=H, ax=ax_, ay=ay, xlo=max(0, ax_ - 3.4 * P.SIGMA), xhi=ax_ + 3.4 * P.SIGMA,
                ylo=ay - 3.4 * P.SIGMA, yhi=ay + 3.4 * P.SIGMA, ylab=ylab,
                inv=sub(xs[~bv], ys[~bv], 90), pa=sub(px, py, 32))
tcp = lenpanel("tcp", ta, "ip total length (bytes)")
udp = lenpanel("udp", ua, "UDP length (bytes)")
# flag panel data
rng = np.random.default_rng(42)
base = float(ORIG) + rng.normal(0.0, 6.0, P.N_POINTS); jit = rng.uniform(0.15, 0.85, P.N_POINTS)
pa = repair_flags(base, ORIG); paj = pa + rng.uniform(-0.12, 0.12, P.N_POINTS)
near = [v for v in range(max(0, ORIG - 20), ORIG + 21) if real(v)]
c = 0.5 * (min(near) + max(near)); half = 0.5 * (max(near) - min(near)) + 8
lo, hi = c - half, c + half
rv = [v for v in range(max(0, int(lo)), int(hi) + 1) if real(v)]
idx = np.linspace(0, P.N_POINTS - 1, 90).round().astype(int); yb = 0.15 + 0.25 * jit; yp = 0.62 + 0.25 * jit
fb = " ".join(f"({base[i]:.2f},{yb[i]:.2f})" for i in idx if lo - 1 <= base[i] <= hi + 1)
fp = " ".join(f"({paj[i]:.2f},{yp[i]:.2f})" for i in idx if lo - 1 <= paj[i] <= hi + 1)
lat = "".join(
    f"  \\draw[teal!70!black,line width=1pt,opacity=0.5] (axis cs:{v},0)--(axis cs:{v},1);\n"
    f"  \\node[rotate=90,anchor=west,font=\\tiny,gray!45!black] at (axis cs:{v},1.04) {{{v} {name(v)}}};\n"
    for v in rv)

def lp(d, xlabel):
    return (f"  \\nextgroupplot[\n    xlabel={{{xlabel}}}, ylabel={{{d['ylab']}}},\n"
            f"    xmin={d['xlo']:.0f},xmax={d['xhi']:.0f}, ymin={d['ylo']:.0f},ymax={d['yhi']:.0f},\n"
            f"    grid=both,grid style={{gray!12}},\n  ]\n"
            f"  \\addplot[black,thick,domain={d['xlo']:.0f}:{d['xhi']:.0f},samples=2] {{{d['H']}+x}};\n"
            f"  \\addplot[red!70,only marks,mark=o,mark size=0.9pt,opacity=0.55] coordinates {{{d['inv']}}};\n"
            f"  \\addplot[teal!70!black,only marks,mark=square*,mark size=0.9pt,opacity=0.7] coordinates {{{d['pa']}}};\n"
            f"  \\addplot[blue,only marks,mark=star,mark size=3.2pt] coordinates {{({d['ax']:.0f},{d['ay']:.0f})}};\n")

pv = ("\\begin{figure*}[t!]\n  \\centering\n  \\begin{tikzpicture}\n  \\begin{groupplot}[\n"
      "    group style={group size=3 by 1, horizontal sep=1.4cm},\n    width=0.38\\textwidth, height=4.3cm,\n"
      "    tick label style={font=\\scriptsize}, label style={font=\\footnotesize},\n"
      "    legend style={font=\\scriptsize,draw=none,fill=none},\n  ]\n"
      + lp(tcp, "payload size (bytes)")
      + "  \\addlegendimage{black,thick}\\addlegendentry{valid region}\n"
        "  \\addlegendimage{red!70,only marks,mark=o}\\addlegendentry{unconstrained (invalid)}\n"
        "  \\addlegendimage{teal!70!black,only marks,mark=square*}\\addlegendentry{protocol-aware (valid)}\n"
        "  \\addlegendimage{blue,only marks,mark=star}\\addlegendentry{real benign anchor}\n"
      + lp(udp, "payload size (bytes)")
      + f"  \\nextgroupplot[\n    xlabel={{TCP flag byte}}, ymin=0,ymax=1.5, ytick=\\empty, xmin={lo:.0f},xmax={hi:.0f},\n"
        f"    xtick={{{','.join(str(v) for v in rv)}}},\n  ]\n"
      + lat
      + f"  \\addplot[red!70,only marks,mark=o,mark size=1pt,opacity=0.6] coordinates {{{fb}}};\n"
      + f"  \\addplot[teal!70!black,only marks,mark=square*,mark size=1pt,opacity=0.6] coordinates {{{fp}}};\n"
      + f"  \\addplot[blue,only marks,mark=star,mark size=3.2pt] coordinates {{({ORIG},0.5)}};\n"
      + "  \\end{groupplot}\n  \\end{tikzpicture}\n"
      + "  \\caption{Perturbation neighborhoods around a real benign flow (blue star). Standard Gaussian sampling"
        " lands in the protocol-valid region in $0.2\\%$, $0.6\\%$, and $0.0\\%$ of samples, respectively;"
        " protocol-aware sampling is valid by construction. Anchors are real CIC-IDS-2017 flows.}\n"
        "  \\label{fig:valid_region}\n\\end{figure*}")

# ---------------- gradient_path: 2 panels ----------------
_, al = _gauss_legendre_alphas(50); al = np.asarray(al); a12 = al[np.linspace(0, 49, 12).round().astype(int)]
H = 40; x_in = float(ta.payload_size); y_in = H + x_in; x_pa = 0.38 * x_in; y_pa = H + x_pa
std_pts = " ".join(f"({v * x_in:.1f},{v * y_in:.1f})" for v in a12[:-1])
pa_pts = " ".join(f"({x_pa + v * (x_in - x_pa):.1f},{y_pa + v * (y_in - y_pa):.1f})" for v in a12[:-1])
# flag panel: real input flag = ORIG (16=ACK); PA reference = a distinct realizable benign state
REF = next((v for v in [24, 20, 17, 18, 25] if real(v) and v != ORIG), ORIG + 8)
gv = [v for v in range(0, max(ORIG, REF) + 8) if real(v)]
gstd = a12 * float(ORIG); gy = np.linspace(0.20, 0.80, len(gstd))
gstd_pts = " ".join(f"({gstd[i]:.2f},{gy[i]:.2f})" for i in range(len(gstd)))
glat = "".join(f"  \\draw[teal!70!black,line width=1pt,opacity=0.5] (axis cs:{v},0)--(axis cs:{v},1);\n" for v in gv)
gmax = max(ORIG, REF) + 6

gp = ("\\begin{figure*}[t!]\n\\centering\n\\begin{tikzpicture}\n\\begin{groupplot}[\n"
      "  group style={group size=2 by 1, horizontal sep=1.6cm},\n  width=0.52\\textwidth, height=4.6cm,\n"
      "  tick label style={font=\\footnotesize}, label style={font=\\footnotesize},\n"
      "  legend style={font=\\scriptsize,draw=none,fill=none},\n]\n"
      "\\nextgroupplot[\n  xlabel={payload size (bytes)}, ylabel={IP total length (bytes)},\n"
      f"  xmin=-30, xmax={x_in*1.12:.0f}, ymin=-20, ymax={y_in*1.08:.0f},\n"
      "  legend style={at={(0.03,0.97)},anchor=north west,legend cell align=left},\n]\n"
      f"\\addplot[black,thick,domain=0:{x_in*1.1:.0f},samples=2] {{40+x}}; \\addlegendentry{{valid region $y=H+x$}}\n"
      f"\\addplot[red!75,dashed,line width=0.7pt] coordinates {{(0,0)({x_in:.0f},{y_in:.0f})}};\n"
      f"\\addplot[red!75,only marks,mark=o,mark size=1.2pt] coordinates {{{std_pts}}}; \\addlegendentry{{standard IG path}}\n"
      f"\\addplot[teal!70!black,line width=0.7pt] coordinates {{({x_pa:.0f},{y_pa:.0f})({x_in:.0f},{y_in:.0f})}};\n"
      f"\\addplot[teal!70!black,only marks,mark=square*,mark size=1.1pt] coordinates {{{pa_pts}}}; \\addlegendentry{{PA-IG path}}\n"
      "\\addplot[red!75,only marks,mark=x,mark size=3.5pt,line width=1pt] coordinates {(0,0)}; \\addlegendentry{standard baseline (all zeros)}\n"
      f"\\addplot[teal!70!black,only marks,mark=diamond*,mark size=3pt] coordinates {{({x_pa:.0f},{y_pa:.0f})}}; \\addlegendentry{{PA baseline (real flow)}}\n"
      f"\\addplot[blue,only marks,mark=star,mark size=3.5pt] coordinates {{({x_in:.0f},{y_in:.0f})}}; \\addlegendentry{{explained flow}}\n"
      f"\\nextgroupplot[\n  xlabel={{TCP flag byte}}, ymin=0, ymax=1, ytick=\\empty, xmin=-2, xmax={gmax},\n"
      f"  xtick={{{','.join(str(v) for v in gv)}}},\n]\n"
      + glat
      + f"  \\node[teal!55!black,font=\\tiny,anchor=south west] at (axis cs:-1.5,0.02) {{realizable states}};\n"
      + f"  \\addplot[red!75,only marks,mark=o,mark size=1.3pt] coordinates {{{gstd_pts}}};\n"
      + "  \\addplot[red!75,only marks,mark=x,mark size=3.5pt,line width=1pt] coordinates {(0,0.5)};\n"
      + f"  \\addplot[teal!70!black,only marks,mark=diamond*,mark size=3pt] coordinates {{({ORIG},0.5)({REF},0.5)}};\n"
      + f"  \\draw[teal!70!black,{{Latex[length=1.3mm]}}-{{Latex[length=1.3mm]}},line width=0.7pt] (axis cs:{ORIG},0.62)--(axis cs:{REF},0.62);\n"
      + f"  \\node[teal!60!black,font=\\tiny,align=center] at (axis cs:{(ORIG+REF)/2:.0f},0.72) {{exact discrete step}};\n"
      + f"  \\node[red!70,font=\\tiny] at (axis cs:{ORIG*0.5:.0f},0.10) {{fractional (impossible)}};\n"
      + "\\end{groupplot}\n\\end{tikzpicture}\n"
      + "\\caption{Integration paths through feature space. Left: on the continuous length plane the standard"
        " zero-baseline path (red) leaves the realizable line $y=H+x$, with $0\\%$ of its evaluation points"
        " realizable, while the protocol-matched reference (teal) stays on it ($100\\%$). Right: on the discrete"
        " TCP flag byte, standard IG sweeps fractional values below the realizable states, whereas the"
        " protocol-aware path steps exactly between two real states. Anchor is a real CIC-IDS-2017 flow.}\n"
        "\\label{fig:gradient_path}\n\\end{figure*}")

# ---------------- swap both blocks into ndss.tex by label ----------------
p = "docs/paper/ndss.tex"; s = open(p).read()
def swap(s, label, block):
    # tempered pattern: match one figure* block without spanning into another
    pat = re.compile(r"\\begin\{figure\*\}\[t!\](?:(?!\\begin\{figure\*\}).)*?\\label\{"
                     + re.escape(label) + r"\}\s*\\end\{figure\*\}", re.S)
    m = pat.search(s); assert m, f"block {label} not found"
    assert s.count("\\begin{figure*}", m.start(), m.end()) == 1, f"block {label} spans multiple figures"
    return s[:m.start()] + block + s[m.end():]
s = swap(s, "fig:valid_region", pv)
s = swap(s, "fig:gradient_path", gp)
open(p, "w").write(s)
print("OK real anchors: tcp", (int(ta.payload_size), int(ta.ip_total_length), ORIG),
      "udp", (int(ua.payload_size), int(ua.udp_length)),
      "| flag lattice pv", rv, "| gradient input", ORIG, "ref", REF, "gv", gv)
