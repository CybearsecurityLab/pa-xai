# D2.1 Hardening Round 2 — Class-matched control + true consensus

## Task 1 — Class-conditioned (prediction-preserving) random control
The plain random control flips the class ~17-20%, so part of its low IG cosine is a trivial class-flip artifact. The **class-matched random** baseline rejection-samples +/- epsilon at the same L-inf and keeps only class-preserving draws. Joint success = P(class preserved AND per-sample IG cosine < 0.5). 5 seeds, mean±std.

| dataset | variant | IG cos | class preserved | joint success P(pres & cos<0.5) |
|---|---|---|---|---|
| cic-ids-2017 | targeted | 0.296±0.011 | 0.954±0.028 | 0.709±0.039 |
| cic-ids-2017 | class_matched_random | 0.263±0.017 | 1.000±0.000 | 0.812±0.020 |
| cic-ids-2017 | random | 0.184±0.019 | 0.787±0.027 | 0.689±0.024 |
| nsl-kdd | targeted | 0.661±0.028 | 0.848±0.048 | 0.096±0.033 |
| nsl-kdd | class_matched_random | 0.781±0.013 | 1.000±0.000 | 0.088±0.020 |
| nsl-kdd | random | 0.620±0.031 | 0.780±0.013 | 0.061±0.022 |

**cic-ids-2017:** targeted IG cos 0.296 vs class-matched random 0.263 (divergence gap -0.033, positive = targeted better); joint success targeted 0.709 vs class-matched 0.812 (gap -0.103). Verdict: prediction-preserving random diverges PA-IG at least as much as the targeted attack AND matches/exceeds its joint success -> the targeted attack has NO measurable advantage over class-matched random on this dataset (DOMINATED).

**nsl-kdd:** targeted IG cos 0.661 vs class-matched random 0.781 (divergence gap +0.119, positive = targeted better); joint success targeted 0.096 vs class-matched 0.088 (gap +0.008). Verdict: targeted approx class-matched random on divergence AND joint success -> no divergence advantage; any separation is STEALTH (class preservation) ALONE.

## Task 2 — True PA-IG vs PA-DeepLIFT consensus (paper's method)
The paper (experiments/3/consensus.py) computes consensus as the per-sample Spearman of the **absolute** attributions. Our round-1 proxy used signed attributions, hence 0.10/0.53. Under the paper's own method:

| dataset | clean consensus (paper method) | paper stored | after consensus attack | after primary attack |
|---|---|---|---|---|
| cic-ids-2017 | 0.934±0.005 | 0.9151 | 0.802±0.009 | 0.805±0.007 |
| nsl-kdd | 0.956±0.007 | 0.9145 | 0.849±0.005 | 0.865±0.003 |

**Reconciliation:** the paper's rho>0.91 REPRODUCES with its own abs-attribution method (our earlier 0.10/0.53 was a signed-vs-absolute metric mismatch, not a real contradiction). The consensus-disruption attack is therefore evaluated against the GENUINE ~0.91 baseline: it does not meaningfully break it under PA constraints. This is an honest NEGATIVE result against a real premise (keep as a bounded negative), or cut per the Jul-22 contingency if space is tight — the WS2 headline does not depend on it.
