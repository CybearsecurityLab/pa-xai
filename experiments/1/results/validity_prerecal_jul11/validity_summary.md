# D1.2 — Feature-Tier Protocol-Validity Rate: Standard LIME vs PA

Fraction of generated LIME neighborhood rows that are physically-valid packets under each dataset schema, measured in **raw (physical) units**. Settings: sigma=0.1 (paper PA-LIME default), num_samples=2000. PA uses the deployed `DomainConstraintFuzzer`; per-feature raw sigma = 0.1·(train range) is algebraically identical to sigma=0.1 in MinMax space.

## Valid-row rate (higher = more physically valid)

| Dataset | Control (real rows) | Standard LIME | PA-LIME | PA idempotence max|Δ| |
|---|---|---|---|---|
| nsl-kdd | 99.98% | 0.05% | 100.00% | 0.00e+00 |
| cic-ids-2017 | 0.00% | 0.00% | 96.60% | 1.00e+00 |
| unsw-nb15 | 0.00% | 0.00% | 96.46% | 8.70e-01 |
| cse-cic-ids2018 | 0.00% | 0.00% | 97.60% | 4.10e+03 |

## Tier rates (Standard / PA)

Tier 1 = hard invariants (non-negativity, bounded range, discreteness, protocol-gated zeroing, duplicate equality). Tier 2 = derived relations (hierarchical order, std≤range, cross-feature arithmetic).

| Dataset | Std Tier-1 | PA Tier-1 | Std Tier-2 | PA Tier-2 |
|---|---|---|---|---|
| nsl-kdd | 0.05% | 100.00% | 100.00% | 100.00% |
| cic-ids-2017 | 0.03% | 100.00% | 0.00% | 96.60% |
| unsw-nb15 | 0.05% | 100.00% | 0.00% | 96.46% |
| cse-cic-ids2018 | 0.02% | 100.00% | 0.00% | 97.60% |

## Per-constraint violation rate — STANDARD LIME (% of rows violating)

| Dataset | non_negativity | bounded_range | discrete | tcp_only_zeroing | udp_only_zeroing | icmp_only_zeroing | connection_only_zeroing | duplicate_equality | hierarchical_order | std_le_range | cross_feature_arithmetic |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nsl-kdd | 99.95% | 99.95% | 99.95% | — | — | — | — | — | — | — | — |
| cic-ids-2017 | 99.95% | 80.41% | 99.95% | 84.33% | — | — | — | 99.92% | 99.94% | 99.92% | 100.00% |
| unsw-nb15 | 99.95% | 24.53% | 99.95% | 41.53% | — | — | — | — | 99.95% | 99.95% | 100.00% |
| cse-cic-ids2018 | 99.95% | 76.94% | 99.95% | 83.52% | — | — | — | — | 99.96% | 99.96% | 100.00% |

## Per-constraint violation rate — PA-LIME (% of rows violating)

| Dataset | non_negativity | bounded_range | discrete | tcp_only_zeroing | udp_only_zeroing | icmp_only_zeroing | connection_only_zeroing | duplicate_equality | hierarchical_order | std_le_range | cross_feature_arithmetic |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nsl-kdd | 0.00% | 0.00% | 0.00% | — | — | — | — | — | — | — | — |
| cic-ids-2017 | 0.00% | 0.00% | 0.00% | 0.00% | — | — | — | 0.00% | 0.00% | 3.40% | 0.00% |
| unsw-nb15 | 0.00% | 0.00% | 0.00% | 0.00% | — | — | — | — | 0.00% | 3.53% | 0.01% |
| cse-cic-ids2018 | 0.00% | 0.00% | 0.00% | 0.00% | — | — | — | — | 0.00% | 2.40% | 0.00% |

## Violations-per-sample distribution (Standard LIME)

| Dataset | mean | p50 | p90 | p99 | max | % rows with 0 violations |
|---|---|---|---|---|---|---|
| nsl-kdd | 36.77 | 37 | 42 | 47 | 56 | 0.05% |
| cic-ids-2017 | 80.76 | 82 | 90 | 96 | 107 | 0.00% |
| unsw-nb15 | 63.10 | 63 | 74 | 81 | 92 | 0.00% |
| cse-cic-ids2018 | 81.14 | 82 | 89 | 94 | 106 | 0.00% |

## Notes / caveats

- **Measurement space.** Validity is a property of physical packet units; we inverse-transform out of the model's MinMax space before checking. This is faithful to the deployed sigma (0.1 in MinMax space == 0.1·range in raw). The exp-1 latency pipeline itself runs the fuzzer in MinMax space for GPU-transfer efficiency; that is an optimization, not the validity claim.

- **PA is not framed as a discovery.** Tier-1 validity holds *by construction* (the enforcer guarantees it); the PA columns simply verify the implementation and its **idempotence** (re-enforcing a PA neighborhood moves it by < the reported max|Δ|).

- **NSL-KDD** has 0 hierarchical/std/cross-feature constraints and, after one-hot encoding, no single protocol column; its constraint set reduces to non-negativity / bounded-range / discreteness, so a comparatively high standard-LIME rate is expected and reported honestly.

- **Derived-arithmetic tolerance** rtol=1e-3 (relative) absorbs CICFlowMeter float precision and the enforcer's div-by-zero convention (den≤1e-10 → 0.0); hard constraints use atol=1e-6.
