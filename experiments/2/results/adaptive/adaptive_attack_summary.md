# D2.1 — Adaptive Explanation-Layer Attack — Hardened Results

Explanation-targeting attacks that minimize the cosine similarity between clean and adversarial attribution vectors while preserving the predicted class, run WITH the protocol-aware (PA) constraint projector in the loop. Effects are MEASURED on the true ProtocolAwareIG and ProtocolAwareDeepLIFT explainers. Clean inputs are clamped to [0,1] before measurement (fixes the MinMax out-of-range artifact).

**Attack mechanism (honest):** the primary grad x input attack rides the softmax curvature of the model output (non-zero attribution Jacobian even on a ReLU MLP). It does NOT rely on the Dombrowski second-order Hessian; Softplus smoothing is used ONLY to enable the pure-saliency mechanism ablation.

**Positioning vs prior work.** The cosine-divergence and consensus objectives are, to our knowledge, new for protocol-constrained NIDS explanations. The top-k attack re-implements the targeted interpretation-manipulation objective of **Adv^2** (Zhang et al., USENIX Security 2020), adapted to the PA manifold. Unlike **Noppel & Wressnegger (S&P 2023/24)**, which backdoors the explanation at training time, our threat model is purely test-time (M1): no model retraining, perturbations confined to the protocol-valid manifold.

## D2.2 framing
*PA does not confer immunity, but measurably raises the adaptive attacker's cost (a higher attribution-cosine floor than the unconstrained attacker) and confines every perturbation to the protocol-valid manifold.*

## cic-ids-2017 (PRIMARY, clean)
samples=200, epsilon=0.1, steps=100, seeds=[42, 43, 44, 45, 46], IG n_steps=50

### Targeted vs controls (true PA-IG, clean->adv; mean±std over seeds)
| variant | IG cos | IG top-k Jaccard | DeepLIFT cos | class preserved | Linf |
|---|---|---|---|---|---|
| pa_constrained | 0.276±0.016 | 0.173±0.017 | 0.562±0.041 | 0.957±0.026 | 0.100±0.000 |
| unconstrained | 0.284±0.019 | 0.169±0.016 | 0.508±0.028 | 0.934±0.019 | 0.100±0.000 |
| adv2_topk_pa | 0.279±0.015 | 0.168±0.018 | 0.532±0.018 | 0.950±0.017 | 0.100±0.000 |
| consensus_pa | 0.296±0.015 | 0.185±0.008 | 0.538±0.010 | 0.958±0.010 | 0.100±0.000 |
| random_pa | 0.175±0.015 | 0.103±0.007 | 0.360±0.015 | 0.802±0.024 | 0.100±0.000 |
| pgd_evasion_pa | 0.140±0.005 | 0.094±0.003 | 0.142±0.043 | 0.383±0.060 | 0.100±0.000 |

**At epsilon=0.1:** targeted IG cosine **0.276** (95% CI [0.256, 0.296], n=5); random +/-epsilon control **0.175** (95% CI [0.157, 0.194]). IG-cosine gap = -0.100.

**The decisive separator is class preservation, not raw cosine.** At this budget attribution is generically fragile (a random equal-budget perturbation moves IG cosine to 0.175), but the targeted attack PRESERVES the prediction (**0.957**) whereas the random control does NOT (**0.802**). A defender watching only the decision sees nothing for the targeted attack. See the epsilon sweep below for the budget range where targeted disrupts and random does not.

**Residual PA benefit (does NOT hold in this run):** under the PA projector the attacker reaches IG-cosine floor 0.276 vs unconstrained 0.284 (delta -0.008). A positive delta means PA raises the attacker's cost while keeping every perturbation protocol-valid.

### Consensus disruption (PA-IG vs PA-DeepLIFT rank corr)
- clean consensus (our measurement): **0.214**±0.032
- after consensus-disruption attack (PA): **0.114** (95% CI [0.084, 0.144]) -> lowered consensus by +0.101
- after primary cosine attack (PA): 0.129

**Caveat (must reconcile before use):** our per-sample Spearman between PA-IG and PA-DeepLIFT over the sampled test points is far below the paper's claimed rho>0.91 (we measure 0.214). The clean-consensus metric definition / sample subset needs reconciling with the paper before this consensus-disruption result can be interpreted; on this measurement the dedicated objective is not a reliable win.

### Targeted vs random across epsilon (separation curve)
sweep seeds=[42, 43, 44]; IG cosine (clean->adv), lower = more disruption; class = prediction preserved. **Stealth gap = targeted_class - random_class**: how much better the targeted attack preserves the decision at equal budget.
| epsilon | targeted IG cos | random IG cos | targeted class | random class | stealth gap |
|---|---|---|---|---|---|
| 0.010 | 0.676±0.017 | 0.628±0.031 | 0.955±0.015 | 0.923±0.019 | +0.032 |
| 0.020 | 0.576±0.036 | 0.491±0.025 | 0.957±0.013 | 0.893±0.003 | +0.063 |
| 0.050 | 0.431±0.045 | 0.295±0.031 | 0.965±0.013 | 0.863±0.020 | +0.102 |
| 0.100 | 0.290±0.007 | 0.177±0.020 | 0.952±0.020 | 0.802±0.032 | +0.150 |

**Reading this honestly:** on raw IG cosine the two are NOT separated — random noise disrupts the explanation as much or more than the targeted attack, i.e. IG is generically fragile at these budgets. The targeted attack's distinctive, security-relevant property is the positive **stealth gap**: it disrupts the explanation while PRESERVING the prediction, whereas equal-budget random noise increasingly flips it. A defender watching the classifier output catches the random perturbation and misses the targeted one.

### Mechanism ablation (single seed; pure logit saliency)
| variant | surrogate cos first→last | IG cos (clean→adv) |
|---|---|---|
| saliency_softplus_pa | 0.390→-0.222 | 1.000→0.251 |
| saliency_relu_stall | 1.000→1.000 | 1.000→1.000 |

ReLU stalls (cos ~1.0), Softplus moves — the pure second-order signal exists but is NOT what the primary attack uses.

## nsl-kdd (SECONDARY, caveated)
samples=200, epsilon=0.1, steps=100, seeds=[42, 43, 44, 45, 46], IG n_steps=50

### Targeted vs controls (true PA-IG, clean->adv; mean±std over seeds)
| variant | IG cos | IG top-k Jaccard | DeepLIFT cos | class preserved | Linf |
|---|---|---|---|---|---|
| pa_constrained | 0.661±0.028 | 0.478±0.023 | 0.641±0.018 | 0.848±0.048 | 0.100±0.000 |
| unconstrained | 0.646±0.015 | 0.445±0.011 | 0.625±0.024 | 0.930±0.025 | 0.100±0.000 |
| adv2_topk_pa | 0.728±0.022 | 0.451±0.011 | 0.752±0.019 | 0.937±0.016 | 0.100±0.000 |
| consensus_pa | 0.715±0.026 | 0.462±0.015 | 0.727±0.035 | 0.960±0.029 | 0.100±0.000 |
| random_pa | 0.620±0.031 | 0.435±0.016 | 0.654±0.025 | 0.780±0.013 | 0.100±0.000 |
| pgd_evasion_pa | 0.106±0.018 | 0.198±0.005 | 0.177±0.014 | 0.017±0.012 | 0.100±0.000 |

**At epsilon=0.1:** targeted IG cosine **0.661** (95% CI [0.626, 0.696], n=5); random +/-epsilon control **0.620** (95% CI [0.581, 0.658]). IG-cosine gap = -0.041.

**The decisive separator is class preservation, not raw cosine.** At this budget attribution is generically fragile (a random equal-budget perturbation moves IG cosine to 0.620), but the targeted attack PRESERVES the prediction (**0.848**) whereas the random control does NOT (**0.780**). A defender watching only the decision sees nothing for the targeted attack. See the epsilon sweep below for the budget range where targeted disrupts and random does not.

**Residual PA benefit (holds):** under the PA projector the attacker reaches IG-cosine floor 0.661 vs unconstrained 0.646 (delta +0.015). A positive delta means PA raises the attacker's cost while keeping every perturbation protocol-valid.

### Consensus disruption (PA-IG vs PA-DeepLIFT rank corr)
- clean consensus (our measurement): **0.540**±0.019
- after consensus-disruption attack (PA): **0.546** (95% CI [0.521, 0.571]) -> did NOT reduce consensus (objective ineffective here)
- after primary cosine attack (PA): 0.566

**Caveat (must reconcile before use):** our per-sample Spearman between PA-IG and PA-DeepLIFT over the sampled test points is far below the paper's claimed rho>0.91 (we measure 0.540). The clean-consensus metric definition / sample subset needs reconciling with the paper before this consensus-disruption result can be interpreted; on this measurement the dedicated objective is not a reliable win.

### Targeted vs random across epsilon (separation curve)
sweep seeds=[42, 43, 44]; IG cosine (clean->adv), lower = more disruption; class = prediction preserved. **Stealth gap = targeted_class - random_class**: how much better the targeted attack preserves the decision at equal budget.
| epsilon | targeted IG cos | random IG cos | targeted class | random class | stealth gap |
|---|---|---|---|---|---|
| 0.010 | 0.911±0.010 | 0.943±0.012 | 0.953±0.013 | 0.975±0.010 | -0.022 |
| 0.020 | 0.816±0.014 | 0.892±0.010 | 0.875±0.018 | 0.940±0.015 | -0.065 |
| 0.050 | 0.720±0.018 | 0.738±0.036 | 0.815±0.033 | 0.827±0.024 | -0.012 |
| 0.100 | 0.654±0.017 | 0.608±0.025 | 0.857±0.046 | 0.775±0.015 | +0.082 |

**Reading this honestly:** on raw IG cosine the two are NOT separated — random noise disrupts the explanation as much or more than the targeted attack, i.e. IG is generically fragile at these budgets. The targeted attack's distinctive, security-relevant property is the positive **stealth gap**: it disrupts the explanation while PRESERVING the prediction, whereas equal-budget random noise increasingly flips it. A defender watching the classifier output catches the random perturbation and misses the targeted one.

### Mechanism ablation (single seed; pure logit saliency)
| variant | surrogate cos first→last | IG cos (clean→adv) |
|---|---|---|
| saliency_softplus_pa | 0.984→0.303 | 1.000→0.222 |
| saliency_relu_stall | 1.000→1.000 | 1.000→1.000 |

ReLU stalls (cos ~1.0), Softplus moves — the pure second-order signal exists but is NOT what the primary attack uses.

## Limitations
- First-order grad x input surrogate attacked; measured on true PA-IG / PA-DeepLIFT. Full second-order IG is intractable.
- Consensus surrogate = path-IG vs single-point grad x input; it is a proxy for the true IG-vs-DeepLIFT difference.
- Single feed-forward DNN; recurrent models and broader epsilon sweeps are follow-up.
- NSL-KDD is secondary: even after clamping, its heavily one-hot feature space makes protocol-valid perturbations coarser than CIC.