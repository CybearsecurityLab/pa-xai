# D2.1 Hardening Round 2 — Class-matched control + true consensus

## Task 1 — Class-conditioned (prediction-preserving) random control
The plain random control flips the class ~17-20%, so part of its low IG cosine is a trivial class-flip artifact. The **class-matched random** baseline rejection-samples +/- epsilon at the same L-inf and keeps only class-preserving draws. Joint success = P(class preserved AND per-sample IG cosine < 0.5). 5 seeds, mean±std.

| dataset | variant | IG cos | class preserved | joint success P(pres & cos<0.5) |
|---|---|---|---|---|
| cic-ids-2017 | targeted | 0.343±0.024 | 0.961±0.008 | 0.657±0.020 |
| cic-ids-2017 | class_matched_random | 0.273±0.019 | 1.000±0.000 | 0.774±0.015 |
| cic-ids-2017 | random | 0.210±0.010 | 0.802±0.028 | 0.661±0.015 |
| nsl-kdd | targeted | 0.694±0.013 | 0.947±0.013 | 0.107±0.017 |
| nsl-kdd | class_matched_random | 0.761±0.013 | 1.000±0.000 | 0.075±0.011 |
| nsl-kdd | random | 0.657±0.018 | 0.832±0.014 | 0.045±0.009 |

**cic-ids-2017:** targeted IG cos 0.343 vs class-matched random 0.273 (divergence gap -0.070); joint success targeted 0.657 vs class-matched 0.774 (gap -0.117). Verdict: targeted approx class-matched random on divergence -> the separator is STEALTH (class preservation) ALONE.

**nsl-kdd:** targeted IG cos 0.694 vs class-matched random 0.761 (divergence gap +0.068); joint success targeted 0.107 vs class-matched 0.075 (gap +0.032). Verdict: targeted diverges PA-IG MORE than class-preserving random (stealth AND stronger divergence).

## Task 2 — True PA-IG vs PA-DeepLIFT consensus (paper's method)
The paper (experiments/3/consensus.py) computes consensus as the per-sample Spearman of the **absolute** attributions. Our round-1 proxy used signed attributions, hence 0.10/0.53. Under the paper's own method:

| dataset | clean consensus (paper method) | paper stored | after consensus attack | after primary attack |
|---|---|---|---|---|
| cic-ids-2017 | 0.935±0.004 | 0.9151 | 0.800±0.008 | 0.799±0.008 |
| nsl-kdd | 0.918±0.006 | 0.9145 | 0.890±0.003 | 0.885±0.003 |

**Reconciliation:** the paper's rho>0.91 REPRODUCES with its own abs-attribution method (our earlier 0.10/0.53 was a signed-vs-absolute metric mismatch, not a real contradiction). The consensus-disruption attack is therefore evaluated against the GENUINE ~0.91 baseline: it does not meaningfully break it under PA constraints. This is an honest NEGATIVE result against a real premise (keep as a bounded negative), or cut per the Jul-22 contingency if space is tight — the WS2 headline does not depend on it.
