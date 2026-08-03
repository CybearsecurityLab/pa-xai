# PA-XAI Formal Theorems — Statements, Proofs, Verification Plans, Self-Audit

**Author:** Fable (theorem formalization). **Date:** 2026-08-02.
**Status:** PROOF + PLAN ONLY — no paper or code edits. Formalizes the sketches in
`NDSS_NOVELTY_ANGLES.md` §3.1–§3.3 against the actual code in `pa_xai/`.
**Correctness discipline:** every constant, assumption, and mechanism below was checked against
the deployed code this session (checks listed in §0); where the original sketch was imprecise or
would not survive review, the corrected statement is given and the discrepancy is flagged in the
self-audit (§5). Nothing here requires touching any measured null.

---

## 0. Code facts verified this session (the ground the proofs stand on)

All checks run 2026-08-02 in this session, in-repo, current working tree
(`perf/xai-latency-optimizations`).

| # | Fact | How verified | Result |
|---|------|--------------|--------|
| V1 | `ConstraintEnforcer.enforce` (P) is **idempotent**: `P(P(X)) == P(X)` | Random 3000×D matrices (mixed scales, planted zeros to trigger co-occurrence/implications), all 6 built-in schemas × protocols {TCP=6, UDP=17, ICMP=1} (and `None` for IIoT), raw units | max&#124;P²X − PX&#124; = **0.0 bit-exact**, every schema × protocol |
| V2 | Protocol-gated index sets (`tcp_only ∪ udp_only ∪ icmp_only ∪ connection_only`) are **disjoint** from every other constraint family (co-occurrence groups, implication antecedents *and* consequents, cross-feature deriveds *and* operands, hierarchical triples, std-range triples, duplicate pairs) in **all 6 schemas** | Structural index-set intersection over `DatasetSchema` | zero overlaps everywhere. This is *why* V1 holds with protocol zeroing active: steps 8–10b can never feed back into steps 5c–7/11 on a second pass |
| V3 | sklearn `Ridge(alpha, fit_intercept=True).fit(X, y, sample_weight=π)` solves `min_w,b Σ_i π_i (y_i − wᵀx_i − b)² + α‖w‖²` with closed form `w = (X_cᵀΠX_c + αI)⁻¹ X_cᵀΠ y`, `X_c` the Π-weighted column-centered design | Closed form vs. `Ridge.coef_` on 300 random configurations (n ∈ {200,1000,5000}, d ∈ {10,40,78}, α ∈ {1e−3,…,10}) | agreement ≤ 1e−6 in all trials |
| V4 | The **OMAB inequality** (Thm 1, both forms) holds numerically against sklearn's actual solver | Same 300 random trials; LHS vs. data-dependent and distribution-free RHS | 0 violations; distribution-free tightness ratio RHS/LHS median ≈ 26, min 1.6 (looseness is real; disclosed) |
| V5 | Deployed PA-LIME: valid-subspace ridge fit, `ridge_alpha = 1.0` (default), weights `π_i = exp(−‖z_i−x‖²/(2·kw²))`, `kw = 0.75√d`; impossible columns **dropped before the fit**, zeros scattered back | `pa_xai/lime/explainer.py:200–242` | confirmed; note the audit instrument `experiments/1/exp_downstream_consequence.py:73–84` uses `exp(−D²/kw²)` (no ½) — Thm 1 is weight-formula-agnostic, but the paper must define π per instrument |
| V6 | Deployed PA-SHAP: backends `tree` (RF/XGB, interventional TreeSHAP) and `deep` (DNN, DeepSHAP; GradientExplainer for RNN); per-protocol enforced background with impossible coordinates **pinned bit-exactly** to the mandated scaled value; instance projected onto the same values | `pa_xai/shap/explainer.py:480–541`, `experiments/1/pa_explainers.py:165,216` | confirmed; kernel backend exists (`_ConstrainedKernelExplainer`) but is **not** the deployed results path |
| V7 | Deployed PA-IG: sequential two-phase path, protocol-matched min-&#124;logit&#124; baseline **hardened** so `baseline[I_P] = x[I_P]`; `multiply_by_inputs=True` (default, deployed); Gauss–Legendre quadrature | `pa_xai/ig/explainer.py:210–342`, `pa_explainers.py:426` | confirmed |
| V8 | Deployed PA-DeepLIFT: captum `DeepLift` (rescale), same baseline hardening, `multiply_by_inputs=True` | `pa_xai/deeplift/explainer.py:211–266` | confirmed |
| V9 | `impossible_indices_for` is the single shared authority for I_P (enforcer, LIME subspace, SHAP pinning, IG/DeepLIFT hardening, and the impossible-mass measurement all import it) | `pa_xai/core/constraints.py:16–69` + call sites | confirmed |
| V10 | Measured ledger inputs: impossible mass exactly 0.0 all methods/models/protocol-datasets; TreeSHAP additivity ≤1e−8; DeepSHAP additivity ≈4.2e−7; IG completeness residual @200 steps: CIC 3.0e−5, CSE 2.0e−4, UNSW 0.036 | `docs/REVALIDATION_STATUS.md` (Opus#1 SHAP FINAL; IG@200 finalization; FINAL HONEST LEDGER) | as cited |

**Notation** (used throughout). Feature space `R^d`. For a flow `x` with protocol `p`,
`I_P = impossible_indices_for(schema, p, ·)` is the protocol-mandated coordinate set and `c_j`
(= 0 in raw units; its MinMax image in scaled space) the mandated value of `j ∈ I_P`.
`P : R^d → R^d` is `ConstraintEnforcer.enforce` (protocol resolved per row, as the audit code does);
`M_P := Fix(P) = Im(P)` is the protocol-valid set (equality of fixed set and image is exactly
idempotence, V1). `f` is the model output being explained (a fixed class's probability/logit;
bounded in [0,1] when it is a probability).

---

## 1. Theorem 1 — Off-Manifold Attribution Bound (OMAB)

### 1.1 Setting (matches the code exactly)

Fix an anchor `x` and a neighborhood matrix `Z ∈ R^{n×d}` (rows `z_1 … z_n`, row 1 = the anchor).
Fix nonnegative locality weights `π = (π_1 … π_n)`, `Σπ_i > 0` (in the deployed explainer
`π_i = exp(−‖z_i−x‖²/(2·kw²))`; in the audit instrument `exp(−‖z_i−x‖²/kw²)`; the theorem needs
only `π_i ≥ 0`). Let `Π = diag(π)`. The LIME surrogate is the sklearn ridge fit (V3): with
`μ = Zᵀπ/Σπ` and `X_c = Z − 1μᵀ` (Π-weighted column centering),

```
w(y) = M⁻¹ X_cᵀ Π y,      M = X_cᵀ Π X_c + αI,   α > 0.
```

Define the model's per-sample **off-manifold sensitivity** on this neighborhood

```
Δ_i = f(z_i) − f(P z_i),        δ = (Δ_1 … Δ_n)ᵀ = f(Z) − f(PZ).
```

Define the two coefficient vectors under **target swap** (same design `Z`, same weights `π`):

```
w_std  = w(f(Z))       (standard LIME: model queried at the raw, generally invalid points)
w_proj = w(f(PZ))      (same regression, model queried at the constraint-repaired points)
```

### 1.2 Theorem (OMAB)

Let `B = Π^{1/2} X_c` with singular values `s_1 ≥ … ≥ s_r > 0`, and let
`C = I − 1πᵀ/Σπ` (the Π-weighted mean-removal operator). Then, **deterministically, per anchor,
with no assumption on `f`, `P`, or the sampling distribution**:

```
(exact)             w_std − w_proj = M⁻¹ X_cᵀ Π δ = M⁻¹ X_cᵀ Π (Cδ)

(data-dependent)    ‖w_std − w_proj‖₂ ≤ [max_j s_j/(s_j² + α)] · ‖Π^{1/2} C δ‖₂

(distribution-free) ‖w_std − w_proj‖₂ ≤ (2√α)⁻¹ · sqrt( Σ_i π_i Δ_i² )
```

**Assumptions, complete list.** (A1) both arms share the design `Z` and weights `π` (target swap
only — see Scope, §1.5); (A2) the surrogate is the sklearn weighted ridge with unpenalized
intercept and `α > 0` (V3, deployed `α = 1`); (A3) `π_i ≥ 0`, not all zero. Nothing else. `P`
need not be idempotent for the inequality itself; idempotence (V1) is what makes `Pz_i` *mean*
"the on-manifold repair of `z_i`" and makes `Δ_i` the model's off-manifold sensitivity rather
than an arbitrary two-point difference.

### 1.3 Proof

*Step 1 (linearity + exact form).* `w(y)` is linear in `y` (V3), so
`w_std − w_proj = M⁻¹X_cᵀΠ(f(Z) − f(PZ)) = M⁻¹X_cᵀΠδ`. Since the columns of `X_c` are
Π-centered, `πᵀX_c = 0`, hence `X_cᵀΠ·(1πᵀ/Σπ) = (X_cᵀπ)(πᵀ)/Σπ = 0`, so
`X_cᵀΠδ = X_cᵀΠCδ`. (This is why the intercept/centering, which the original sketch ignored,
costs nothing: the centered design annihilates the weighted-mean component of `δ`
automatically.)

*Step 2 (operator norm).* Write `X_cᵀΠ = BᵀΠ^{1/2}` with `B = Π^{1/2}X_c`, and let
`B = USVᵀ` be an SVD. Then `M = VᵀᵀS²Vᵀ`-diagonalizable: `M = V(S² + αI)Vᵀ` on the row space
(and `αI` on its complement, where `X_cᵀΠδ` has no component), so

```
M⁻¹X_cᵀΠ (Cδ) = V (S² + αI)⁻¹ S Uᵀ Π^{1/2} (Cδ),
```

whence `‖w_std − w_proj‖₂ ≤ [max_j s_j/(s_j²+α)] · ‖Π^{1/2}Cδ‖₂`. That is the data-dependent
form.

*Step 3 (distribution-free constant).* For `s ≥ 0`, `s/(s²+α)` is maximized at `s = √α` with
value `1/(2√α)` (AM–GM: `s² + α ≥ 2s√α`). And `C` is the Π-orthogonal projection onto the
complement of `span{1}` in the inner product `⟨u,v⟩_Π = uᵀΠv` (idempotent: `C² = C`;
self-adjoint w.r.t. Π), hence Π-non-expansive: `‖Π^{1/2}Cδ‖₂ ≤ ‖Π^{1/2}δ‖₂ = sqrt(Σπ_iΔ_i²)`.
Combining gives the distribution-free form. ∎

*(Numerical confirmation V4: 300 random sklearn configurations, zero violations of either form,
closed form matches `Ridge.coef_` to 1e−6.)*

### 1.4 Corollaries

**Corollary 1a (manifold-consistency ⇒ zero explanation divergence).**
If the model is manifold-consistent on the neighborhood — `Δ_i = 0` for all `i`, i.e. `f(z_i) =
f(Pz_i)` — then `w_std = w_proj` **exactly** (immediate from the exact form; no bound needed).

**Corollary 1b (certification — contrapositive of 1a).**
If the computed target-swap divergence is nonzero, `w_std ≠ w_proj`, then `∃ i : f(z_i) ≠
f(Pz_i)`: **the model provably responds to off-manifold displacement of the queries.** A
measured nonzero swap-arm divergence is therefore a *certificate* of nonzero off-manifold
sensitivity — the explanation change and the model-direct divergence (predicted-probability gap
0.12–0.14, JS 0.03–0.06, measured on the same anchors) are two sides of one exact identity, not
two co-reported observations.
*Logical direction is one-way and must be stated as such:* `M⁻¹X_cᵀΠ` has a nontrivial null
space (n > d), so `w_std = w_proj` does **not** certify `δ = 0`. Divergence certifies
sensitivity; agreement certifies nothing.

**Corollary 1c (Lipschitz / sampler-geometry reading, interpretive only).**
If additionally `f` is `L`-Lipschitz on `conv(Z ∪ PZ)`, then `|Δ_i| ≤ L·‖z_i − Pz_i‖`, so

```
‖w_std − w_proj‖₂ ≤ (2√α)⁻¹ · L · sqrt( Σ_i π_i ‖z_i − P z_i‖² )
```

— attribution bias ≤ (2√α)⁻¹ × local slope × Π-weighted off-manifold excursion of the sampler.
`L` is not estimated for the deployed DNN; present this as interpretation (it connects the bound
to the sampler-geometry figure), never as a computed bound.

### 1.5 Scope, honesty, and looseness (state all of this in the paper)

1. **Target-swap leg only.** The deployed proj arm of `exp_downstream_consequence.py` refits the
   surrogate on the *projected design* — `w(PZ, f(PZ))` — i.e. both design and targets change.
   Decompose:

   ```
   w(Z, f(Z)) − w(PZ, f(PZ)) = [w(Z,f(Z)) − w(Z,f(PZ))]  +  [w(Z,f(PZ)) − w(PZ,f(PZ))]
                                └── bounded by Theorem 1 ──┘   └── design-change leg: EMPIRICAL ──┘
   ```

   Theorem 1 bounds the first bracket. The second (and the further fuzzer-resampling leg,
   proj → PA) is reported empirically via the existing ablation, not bounded. The verification
   plan (§1.6) adds the swap arm so the bounded quantity is *measured as defined*.
2. **Looseness is real.** On random synthetic configurations the distribution-free form is loose
   by a median factor ≈26 (V4). On real anchors the realized ratio is an empirical output of
   §1.6 and is reported as measured, whatever it is. The theorem's role is **structural control**
   (zero sensitivity ⇒ zero divergence; divergence ⇒ sensitivity; computable per-anchor cap),
   not tight prediction. The data-dependent form and the exact form should be reported alongside
   the clean constant.
3. **Kernel-formula discrepancy** (V5): explainer uses `exp(−D²/2kw²)`, audit instrument
   `exp(−D²/kw²)`. The theorem covers any `π ≥ 0`, so both are covered, but π must be defined
   per instrument in the paper — do not present one formula as "the" LIME kernel.
4. **Row-wise protocol.** In the audit instrument the Gaussian perturbs the protocol column, and
   `enforce_all` projects each row w.r.t. its *own* (perturbed) protocol; `P` is then the
   row-wise map and `M_P` the union of per-protocol valid sets. Still a single well-defined
   idempotent map (V1 covers each protocol branch); say so in one sentence.
5. **Deployed PA-LIME uses the valid-subspace design.** The theorem as applied in the audit uses
   the full-design surrogate (the audit instrument's own choice, `lime_surrogate`). When applied
   to the subspace design instead, the same proof goes through verbatim with `Z` replaced by
   `Z[:, keep]` — the constant `(2√α)⁻¹` is design-independent. Either instantiation is honest;
   pick one and say which.

### 1.6 Empirical verification plan (ship as measured)

**Instrument.** Extend `experiments/1/exp_downstream_consequence.py` with a persistence flag
(`--save-omab`), adding per-anchor (no change to any existing output):
- `f(std_nb)` and `f(P·std_nb)` (the projected cloud is already built — `proj_nb`; the only new
  model queries are none: both prediction vectors are already computed for the std and proj
  arms);
- the swap-arm fit `w_swap = w(std_nb, f(proj_nb))` (one extra `Ridge` fit per anchor,
  milliseconds);
- arrays saved to `experiments/1/results/perunit/omab_{dataset}.npz`:
  `w_std (n_anchors×d)`, `w_swap`, `w_proj`, `pi (n_anchors×2000)`, `delta (n_anchors×2000)`,
  `sv_max_gain (n_anchors,)` (realized `max_j s_j/(s_j²+α)`), anchor indices, seeds.

**Computation** (read-only analysis script, e.g. `experiments/1/analyze_omab.py`):
per anchor compute LHS `‖w_std − w_swap‖₂`; RHS-exact (`‖M⁻¹X_cᵀΠδ‖` — must equal LHS to solver
tolerance, ≤1e−8 relative: this is the *unit test* of the identity); RHS-data-dependent;
RHS-free `(2√α)⁻¹·sqrt(Σπ_iΔ_i²)`.

**Report** (all as measured):
1. **Bound check:** LHS ≤ RHS for every anchor (theorem ⇒ must hold; any violation beyond float
   tolerance is a bug in the instrument, to be found before publishing).
2. **Tightness:** distribution of RHS/LHS (median, IQR) for both RHS forms, per dataset.
3. **Monotonicity (a genuine held-data prediction of the mechanism, not implied by the bound):**
   Spearman ρ between per-anchor `sqrt(Σπ_iΔ_i²)` and LHS across the n=200 anchors × 3 protocol
   datasets (CIC-2017, CSE-2018, UNSW), DNN. The theorem guarantees only small-RHS ⇒ small-LHS;
   a positive ρ is corroboration of first-order dominance, a null ρ is a reportable finding about
   higher-order terms. Frame exactly this way.
4. **The 346 LOIC-UDP flows:** run the same per-flow computation on the RRA flow set
   (CSE-CIC-IDS2018, class DDOS-LOIC-UDP, the `exp_rra_udp_expanded.py` test indices) so the
   bound is verified on the paper's headline attack cohort as well as the random anchors.
5. **Corollary 1b in print:** one sentence tying measured nonzero swap divergence to certified
   off-manifold reliance, with the one-way-direction caveat.

**Cost:** hours (DNN first; RF/XGB optional). No new model training, no new data.

---

## 2. Theorem 2 — Unified Soundness + Budget Conservation

### 2.1 Definitions

**Protocol-degenerate generation.** Fix flow `x` with protocol `p`, mandated set `I_P`, mandated
values `c_j`. An attribution method's *evaluation ensemble* is the set of all model-input points
it queries plus all references/baselines it uses. The ensemble is **protocol-degenerate on
`I_P`** if every point in it (instance, every reference row, every path/interpolation point)
holds each `j ∈ I_P` at the same value `c_j`.

Each deployed PA method achieves protocol-degeneracy by construction:
- **PA-SHAP (tree/deep):** enforced per-protocol background with `background[:, I_P] = c`
  pinned bit-exactly, instance projected to the same `c` (V6). Real non-TCP flows already carry
  `c` (measured no-op; ledger), so on evaluation data the projection changes nothing.
- **PA-IG:** baseline hardening `baseline[I_P] = x[I_P]`; the Phase-1 path holds every
  coordinate of `I_P` fixed (continuous coords interpolate between equal endpoints ⇒ constant;
  discrete coords held at baseline ⇒ constant) (V7).
- **PA-DeepLIFT:** same hardening; the ensemble is the pair `{baseline, x}`, equal on `I_P` (V8).
- **PA-LIME:** *not* protocol-degenerate — the fuzzer resamples the protocol column, so the
  neighborhood is mixed-protocol and TCP rows carry varying TCP-only values. PA-LIME's guarantee
  comes from a second mechanism, **subspace exclusion**: coordinates `I_P` are removed from the
  surrogate's degrees of freedom before the fit and assigned exactly 0 (V5).

### 2.2 Theorem (Soundness: exact zero on `I_P`)

For every `j ∈ I_P`, the attribution `φ_j` produced by the deployed PA pipeline is **exactly
zero**, under the per-method conditions below.

**(a) PA-SHAP, interventional TreeSHAP (RF/XGB).** The interventional game is
`v(S) = (1/R) Σ_r f(x_S, r_{S̄})` over the `R` enforced background rows. If `x_j = r_j (= c_j)`
for every `r`, then for every coalition `S` the composite points defining `v(S ∪ {j})` and
`v(S)` are identical vectors, so `v(S∪{j}) = v(S)`: `j` is a **null player**, and the Shapley
value — a linear combination of the differences `v(S∪{j}) − v(S)` — is exactly 0. Interventional
TreeSHAP computes this game's Shapley values exactly (polynomial-time exact algorithm), so the
computed `φ_j = 0` up to float roundoff of sums of exact zeros — and in fact the code path pins
instance and background to the *same float* (`_mandated_for`), making every difference a hard
`0.0`. *Condition:* bit-exact pinning (V6). *Measured:* per-row max impossible mass = 0.0
(ledger).

**(b) PA-SHAP, DeepSHAP / expected-gradients (DNN).** DeepSHAP is not an exact Shapley
computation; its per-reference attribution is `m_j(x, r) · (x_j − r_j)` (chain-composed rescale
multipliers), averaged over references; GradientExplainer's is
`(x_j − r_j) · ∂f/∂x_j` at interpolants, averaged. With `x_j − r_j = 0.0` bit-exactly for every
reference, every term is `m · 0.0 = 0.0` **provided the multiplier/gradient is finite** (IEEE
754: finite × 0.0 = 0.0; only ±inf/NaN × 0.0 is NaN). *Condition:* finite intermediate
multipliers — guaranteed in practice by captum/shap's ε-guarded rescale rule and checked by the
acceptance gate. This is a *float-exact* result, one epistemic notch below (a)'s
algorithm-exact result; the paper should keep the distinction (ledger flag: "float-exact,
assertion is the gate"). *Measured:* exactly 0.0.

**(c) PA-LIME (subspace surrogate).** Structural: coordinates `I_P` are not columns of the
design matrix; the returned vector sets them to literal `0.0`
(`attributions[keep] = coef_`; `attributions` initialized to zeros). Exact zero **by
construction, unconditional** — but by *exclusion*, not by null-player degeneracy (the deployed
neighborhood is mixed-protocol; see 2.1).

**Lemma (c′) — the exclusion is implied, not an extra modeling choice.** *If* the neighborhood
is protocol-degenerate on `I_P` (each column `j ∈ I_P` constant), then the full-design centered
ridge fit satisfies `w_j = 0` for `j ∈ I_P` **and** coincides with the subspace fit on the
remaining coordinates. *Proof:* a constant column centers to the zero column; then
`X_cᵀΠX_c` and `X_cᵀΠy` are block-structured with zero blocks in the `I_P` rows/columns, so the
normal equations `(X_cᵀΠX_c + αI)w = X_cᵀΠy` decouple: the `I_P` block reads `α·w_j = 0 ⇒ w_j =
0` (here `α > 0` is essential), and the kept block is exactly the subspace normal equations. ∎
*Honest scope:* the lemma's hypothesis holds for a projection-only (enforced, non-resampled)
neighborhood, **not** for the deployed fuzzer neighborhood. The correct paper sentence is: "on
enforced neighborhoods the subspace restriction is implied by the ridge itself; on the deployed
resampled neighborhood it is the mechanism that preserves the guarantee."

**(d) PA-IG (sequential path).** Split `I_P` by feature type. Continuous `j ∈ I_P`: the Phase-1
attribution is `A_j = [Σ_k ω_k ∂f/∂x_j(path_k)] · (x_j − b_j)` with `x_j − b_j = 0` by baseline
hardening, so `A_j = 0` exactly, **provided** (i) `multiply_by_inputs=True` (deployed default,
V7 — with `multiply_by_inputs=False` the code returns raw averaged gradients and the guarantee
FAILS; this is a stated condition, not a footnote) and (ii) the path gradients are finite.
Discrete `j ∈ I_P`: Phase 2 attributes only to coordinates in `changed = {j : x_j ≠ b_j}`;
hardening removes `I_P` from `changed`, so `A_j = 0` exactly. Additionally every path point
holds coordinate `j` at `c_j` — the model is never queried off the mandated value on `I_P`. ∎

**(e) PA-DeepLIFT (rescale).** Attribution is `m_j(x, b)·(x_j − b_j)` with `x_j − b_j = 0.0`
bit-exactly by hardening ⇒ exact 0 under the same finite-multiplier and
`multiply_by_inputs=True` conditions as (b)/(d). *Model-class condition:* rescale-rule support
for all nonlinearities (the constructor warns and falls back to gradients on
GELU/SiLU/Mish — the deployed DNN/CNN family is ReLU-based, so the condition holds; state it). ∎

**Explicitly out of scope (do not claim):** KernelSHAP with finite `nsamples`. The null-player
argument gives `v(S∪{j}) = v(S)` for the *game* (the constrained predict enforces both composite
points to identical vectors — this uses V2: gated coordinates feed no other constraint, so
enforcement of `j` cannot alter other coordinates), and exact-enumeration KernelSHAP would
therefore return `φ_j = 0`. But sampled KernelSHAP solves a weighted regression on a random
subset of coalitions, where mask-column correlation can assign `j` a nonzero coefficient; the
zero holds in expectation/consistency only. The deployed results path never uses the kernel
backend (V6). One honest sentence: "the exact-zero theorem covers the deployed tree and deep
backends; sampled KernelSHAP satisfies it only in expectation."

**Remark (protocol coordinate itself — semantic asymmetry, disclose).** For SHAP the enforced
background also fixes the *protocol column* to the flow's protocol, and for IG/DeepLIFT the
baseline is protocol-matched — so the protocol coordinate also receives (exactly or nearly) zero
and explanations are *conditional on the protocol*. PA-LIME deliberately keeps the protocol
column in the design. This asymmetry is already flagged in the ledger (PI sign-off item); the
theorem statement should define the zero-set as `I_P` and note the protocol coordinate's status
per method in one sentence, rather than silently folding it into `I_P` (it is not in
`impossible_indices_for`'s return set).

### 2.3 Corollary (Budget conservation)

For the efficiency-satisfying members, the attribution budget is both **conserved** and **spent
entirely on expressible coordinates**:

```
Σ_{j ∉ I_P} φ_j  =  Σ_j φ_j  =  f(x) − E_bg[f(r)]        (SHAP; per-reference r_P for IG/DL: f(x) − f(r_P))
```

with per-method precision:

| Method | Conservation status | Guarantee | Measured residual |
|---|---|---|---|
| PA-TreeSHAP (interventional) | exact (local accuracy of the exact algorithm) | proof | additivity ≤ 1e−8 (gate 1e−3) |
| PA-DeepSHAP | approximate (DeepSHAP is not axiomatically efficient) | empirical | ≈ 4.2e−7 relative |
| PA-IG (sequential path) | exact **up to Phase-1 quadrature residual**: Phase 2 contributes `F(x) − F(mixed)` exactly; Phase 1 approximates `F(mixed) − F(b)` by Gauss–Legendre, so the completeness delta *is* the quadrature error | proof + quadrature bound | @200 steps: CIC 3.0e−5, CSE 2.0e−4, UNSW 0.036 (→0 in the step limit; sweep table in ledger; exp2 cells at 50 steps disclosed) |
| PA-DeepLIFT | summation-to-delta of the rescale rule (exact in exact arithmetic for supported ops) | proof (conditional on rescale support) + measured convergence delta | delta available via `return_convergence_delta` |
| PA-LIME | **excluded — LIME satisfies no efficiency axiom**; no conservation claim | n/a | n/a |

*Proof of the IG row (the only nontrivial one).* Phase-1's batched Gauss–Legendre sum applied to
the sequential path `γ(α)` (continuous coords interpolating, discrete at baseline) approximates
`∫₀¹ ⟨∇f(γ(α)), γ'(α)⟩ dα = F(x_mixed) − F(b)` (fundamental theorem of calculus along the
path); its per-coordinate splitting is exact IG on the continuous block. Phase-2 adds
`F(x) − F(x_mixed)` exactly (a computed difference, distributed over changed discrete
coordinates — the equal split is a design choice affecting per-coordinate values, never the
sum). Total: `Σφ = F(x) − F(b) + ε_quad`, with `ε_quad` the Phase-1 quadrature residual only. ∎

**"Wasted attribution budget" (corollary name only — no new empirical claim).** Under standard
(non-degenerate) generation, the same efficiency axiom forces
`Σ_{j∈I_P} φ_j^std = [f(x) − E[f(r)]] − Σ_{j∉I_P} φ_j^std ≠ 0` whenever the measured impossible
mass is nonzero: the measured 3–66% of |budget| is, by the axiom itself, spent on coordinates no
flow of protocol `p` can express. This is the efficiency axiom's *name* for the already-measured
impossible mass; per the anti-shopping rule it is presented with the existing numbers only.

### 2.4 Empirical verification plan

Everything here is a re-assertion of already-passing gates plus two cheap additions; no new
science, and that is the point — the theorem is *already mechanically verified*:

1. **Existing acceptance gate** (`experiments/1/verify_pa_100.py`): per-row **max** impossible
   mass ≤ 1e−6 across 3 protocol datasets × {RF, XGB, DNN} × 4 methods; tree additivity via
   `check_additivity=True` + manual identity (tol 1e−3, measured ≤1e−8); deep additivity
   relative tol 1e−2 (measured 4.2e−7). Re-run before camera-ready; cite as the theorem's
   verification, per method with its guarantee class (proof / float-exact / empirical).
2. **Bitwise-zero addendum** (few lines in the verify script's report, or a read-only script):
   report `np.max(np.abs(attr[:, I_P]))` **== 0.0** (not ≤ tol) per method on the UDP flow sets
   (n = 1779/1401/695) — the ledger says this already holds; print it as `0.0e+00` per cell so
   the paper can say "exactly zero, bitwise" for tree/LIME/IG/DeepLIFT and "0.0 observed,
   float-exact mechanism" for DeepSHAP.
3. **Budget columns:** per-flow arrays of `Σφ − (f(x) − baseline_term)` per method (IG: the
   existing `ig_abs_max_delta` sweep at n_steps ∈ {50, 100, 200} — already produced; DeepLIFT:
   one run with `return_convergence_delta=True` over the UDP sets; TreeSHAP/DeepSHAP: from
   `expected_value` + prediction, already in verify). Report max/median per dataset in the
   theorem's table.
4. **Lemma (c′) spot-check** (optional, cheap): on one projection-only neighborhood per dataset,
   fit full-design ridge and subspace ridge; assert `w_full[I_P] = 0` exactly and
   `w_full[keep] == w_subspace` to 1e−8. This turns the lemma into a tested statement.

### 2.5 Placement / contribution upgrade

One theorem + a five-row corollary table replaces four scattered per-method arguments. It is the
formal backbone of the "exact-zero guarantee at native backend speed" novelty defense (vs.
Aas/Frye on-manifold-SHAP, which is estimated, and CHILLI, which is density-heuristic): PA's
zero is **derived from the protocol spec and provable**, with the guarantee class (proof /
float-exact / empirical) printed per method — the same "guarantee column" the benchmark (§5 of
the novelty doc) uses.

---

## 3. Definition + Proposition 3 — Feasible-Intervention Semantics (scoped)

### 3.1 Definition (realizable intervention set)

For flow `x` with protocol `p` and valid set `M_P`:

```
A_P(x) = { do(x_S ← v_S) : S ⊆ {1..d}, (v_S, x_{S̄}) ∈ M_P }
```

— the set of coordinate interventions whose result is a physically expressible flow of protocol
`p`. An explanation query is **feasible** if every model evaluation it induces is the result of
some member of `A_P(x)` (equivalently: every query point lies in `M_P` and differs from `x` only
on intervened coordinates).

### 3.2 Proposition

**(i) Standard attribution queries are almost-everywhere infeasible.** Standard LIME
neighborhoods, KernelSHAP composites, and straight-line IG paths on the audited datasets induce
evaluations outside `M_P` at the measured rate ≥ 99.95% (this is EPV *restated* — no new
number). The counterfactual each such attribution encodes has an unrealizable antecedent ("had
this UDP flow's TCP window been 8192 …"), i.e. it answers a question about no possible flow of
the input's protocol.

**(ii) PA attributions are the same attribution functionals restricted to `A_P(x)`.** For
PA-SHAP the game `v_P(S) = E_{r~bg_P}[f(x_S, r_{S̄})]` evaluates only points in `M_P`
(instance and enforced background are in `M_P`; composites agree with real flows on the mandated
set and are enforced), and its null players include every `j ∈ I_P` (Theorem 2a) — PA-SHAP *is*
the Shapley value of the feasibility-restricted game. For PA-IG/PA-DeepLIFT the path/reference
pair lies in `M_P` coordinate-wise on `I_P` and consists of realizable flows (real training
flows as references; sequential path avoiding fractional discrete states). For PA-LIME the
surrogate's hypothesis space is restricted to the coordinates a protocol-`p` flow can express.

### 3.3 What this does and does NOT claim (verbatim into the paper)

- **It is semantics, not causal inference.** No structural causal model of traffic generation is
  posited; no identification, no unconfoundedness, no do-calculus beyond the *definition* of a
  restricted intervention set; nothing is estimated from data — `A_P(x)` is derived from
  protocol specifications (RFC-level arithmetic), which is precisely what distinguishes it from
  conditional/on-manifold Shapley proposals that must *estimate* the data manifold.
- Relative to the interventional-vs-conditional Shapley debate (Janzing et al. 2020 — citation
  must pass the standing search+verify gate first): our position is that in NIDS the
  interventional reading must be restricted to feasible interventions, and the restriction is
  spec-derivable. PA-SHAP's reference distribution is the *enforced benign background* (an
  interventional construction over `M_P`), **not** the conditional data distribution — so this
  is not conditional Shapley restated; it is interventional Shapley with a hard feasibility
  constraint.
- The word "necessary" stays: feasibility is a necessary condition for an attribution's
  counterfactual to be about the system under audit; it is *not* claimed sufficient for
  faithfulness (the paper's own faithfulness ties and planted-signal negative stand, verbatim).

### 3.4 Empirical verification plan

None — deliberately. The proposition's clause (i) is the measured EPV; clause (ii) is Theorem
2 + code construction. Proposing a new metric here would be metric-shopping (novelty doc §4).
The only artifact is one definition box + one proposition paragraph in the paper.

---

## 4. Where each result goes in the paper (`docs/paper/ndss.tex`)

| Result | Placement | Upgrade |
|---|---|---|
| Def. + Prop. 3 (feasibility semantics) | §II-C "The Semantic Gap" (l.130) — one definition box; or fold into §III-C intro | Sharpens "necessary condition" into a reusable formal object; frames the whole audit |
| Theorem 2 + budget corollary table | §III-C "The PA-XAI Engine" (l.257) — replaces the four per-method guarantee paragraphs; verification numbers cited from the gate | Four scattered arguments → one citable theorem with a guarantee-class column; the benchmark's "proof" column points here |
| Theorem 1 (OMAB) + Cor. 1a/1b + tightness/monotonicity measurements | §IV "Domain-Validity Audit" (l.348), immediately before the downstream-consequence results; proof to appendix, statement + corollary in main body | The three headline measurements (EPV ≈ 0.05% valid, model-output divergence, explanation change) become premise, mechanism, and certified consequence of one inequality — the direct answer to W1 "mostly-null audit" and W4 "modest conceptual novelty" |
| "Wasted attribution budget" naming | one sentence where impossible mass is introduced | principled name, zero new claims |

---

## 5. Blunt correctness self-audit

**Theorem 1 (OMAB): TRUE and defensible as stated here.** Deltas from the novelty-doc sketch,
all incorporated above — each would have been a review vulnerability:
1. The sketch's `A = (Z̃ᵀΠZ̃+αI)⁻¹Z̃ᵀΠ` ignored the intercept. sklearn centers with Π-weighted
   means; the proof must (and now does) handle it — Step 1 shows the centered design annihilates
   the mean component, so the stated constant survives *unchanged*. Verified numerically against
   sklearn (V3/V4). Had we shipped the sketch's version, a careful reviewer running the numbers
   with `fit_intercept=True` could not have reproduced the exact form.
2. The bound is **per-instrument in π**: deployed explainer and audit instrument use different
   kernel formulas (V5). The theorem is π-agnostic; the paper must not present a single kernel
   formula as shared.
3. Idempotence of `P`: **verified bit-exact this session** (V1), including with protocol-gated
   zeroing active — which the repo's own unit tests did *not* cover (they run
   `protocol_value=None` / empty gated sets). The structural reason it survives gating is the
   verified empty intersection V2. Recommendation: add a schema-level regression test asserting
   V1+V2 for real schemas so a future constraint edit cannot silently break the theorem's
   premise (test addition, not code change; user-gated).
4. Scope: target-swap leg only; the deployed proj arm changes the design too. The triangle
   decomposition in §1.5 must appear in the paper, or a reviewer will observe that the measured
   overlap numbers are not the bounded quantity. The swap arm must actually be measured (§1.6) —
   currently it is **not** computed anywhere in the repo.
5. Looseness: real (median ≈26× on synthetic). Present as structural control + report measured
   tightness; never as a tight predictor. Corollary 1b is one-directional; the converse is
   false (nontrivial null space) and §1.4 says so.

**Theorem 2 (Soundness/Budget): TRUE for the deployed pipeline, with the per-method conditions
made explicit.** Corrections vs. the sketch:
1. The sketch's clause (b) implied PA-LIME's zero follows from column constancy. **False for the
   deployed fuzzer neighborhood** (protocol resampled ⇒ mixed-protocol ⇒ gated columns vary).
   The deployed mechanism is subspace exclusion (unconditional); constancy yields only the
   conditional Lemma (c′). The unified theorem is therefore stated with two mechanisms
   (degeneracy for SHAP/IG/DeepLIFT; exclusion for LIME). Shipping the sketch's version would
   have been a *provably wrong* claim about the code.
2. KernelSHAP: exact zero **not provable** for finite sampling; scoped out explicitly (deployed
   backends are tree/deep only, V6). The game-level null-player equality does hold — and its
   proof needs V2 (gated coordinates feed no other constraint), a dependency the sketch never
   identified.
3. DeepSHAP/expected-gradients zero is **float-exact** (finite × 0.0), one notch below
   TreeSHAP's algorithm-exact; the paper keeps the distinction (it already does in the ledger).
4. IG/DeepLIFT zeros are conditional on `multiply_by_inputs=True` (deployed default, verified
   V7/V8) and finite gradients/multipliers; DeepLIFT additionally on rescale-supported
   activations (deployed models qualify). Stated as conditions.
5. Budget conservation: **LIME must be excluded** (no efficiency axiom) — the sketch's "for the
   efficiency-satisfying members" already implied this; the table now says it in print. IG's
   conservation is exact *only up to Phase-1 quadrature*, and UNSW's measured 0.036 @200 steps
   is disclosed in the theorem's own table, not hidden in an appendix.
6. The protocol coordinate itself is zeroed for SHAP (and matched for IG/DeepLIFT) but retained
   for LIME — a semantic asymmetry the theorem statement must acknowledge (it is not in `I_P`).
   PI sign-off item already open in the ledger.

**Proposition 3 (Semantics): safe as a definition + restatement; the only failure mode is
overclaim.** It must never be called a causal-identification result; §3.3's non-claims are the
defense. The genuine differentiator to argue (and it is true of the code): the feasibility
restriction is *spec-derived and enforced exactly*, whereas on-manifold/conditional-Shapley
lines estimate the manifold. Citation of Janzing et al. only after the search+verify gate.

**What could still bite (residual risks):**
- OMAB tightness on real anchors may be worse than the synthetic median 26×; that is a
  reportable number, not a threat to the theorem — but decide *now* (and keep) the framing of
  §1.5.2 regardless of the realized ratio.
- The monotonicity Spearman (§1.6.3) can come out null; pre-committed reading: "first-order term
  does not dominate at these radii" — reportable either way. Do not promote it to a claim in
  advance.
- DeepSHAP's zero relies on captum/shap internals keeping multipliers finite; the acceptance
  gate (per-row max, all flows) is the guard. Keep the gate in CI for camera-ready.
- If any future schema adds a constraint whose operands intersect a protocol-gated set, V1/V2
  (and with them Theorem 1's interpretation and Theorem 2(a)'s KernelSHAP-game argument) can
  silently break — hence the recommended regression test in audit item 3.
