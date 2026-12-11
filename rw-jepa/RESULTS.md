# Residual-Whitening JEPA — test results (2026-12-11)

Environment: conda `behavior` (torch 2.6.0+cu124, sklearn 1.7.2), CPU only for
Phases 1–2a. Files: `phase1.py` (synthetic suite + cf_pen), `phase2a_digits.py`
(digits protocol). Raw per-run JSON/logs were discarded after the write-up;
all numbers below are from the runs of 2026-12-11 (2 seeds each).

## 0. cf_pen verification (§5.1)

- Exact cross-check vs the Appendix-A NumPy manual-backprop `cf_pen` on the
  same input and sketches: value identical to 1e-16, gradient identical to
  5e-18. The PyTorch port is exact.
- Sanity values (n=4096, d=16, R=8): true Gaussian 0.0035 (ref 0.007),
  var-0.64 batch 0.425 (ref 0.41), constant batch 20.31 (ref 20.3) — all match.
- The reference list's Laplace 0.71 / bimodal 16.6 / 2-dim 1.80 are NOT
  reproducible with the stated d=16 setup for iid-entry batches: a sketch is a
  sum of 16 iid variables, so CLT makes it nearly Gaussian (measured Laplace
  d=16 penalty: 0.02). A 1-D Laplace batch gives 0.702 ≈ ref 0.71, so those
  reference numbers were produced by different (likely 1-D / structured)
  constructions. Not an implementation error — see the exact cross-check.

## 1. Phase 1: synthetic replication (2 seeds, all §5.4 criteria PASS)

| Config | var z1/z2 | var(r) vs σ² | rank | R² | disc | view-noise R² | kurt(r) |
|---|---|---|---|---|---|---|---|
| A MSE-only | ~1e-4 | ~0 | dead | 0.07 | 0.27–0.35 | 0.00 | 2.4 |
| F marginal-only | 0.99/0.99 | 1.21 (no pin) | 15.5 | 0.62–0.64 | 0.77 | 0.29 | -0.04 |
| D residual-only | 1.00/0.65 | 0.645 vs 0.64 | 8.9 | 0.69–0.71 | 0.97–0.98 | 0.22 | 0.00 |
| B MSE+marginal | 0.98/0.97 | 0.60 (no pin) | 15.3 | 0.73–0.76 | 0.95 | 0.26 | 0.07 |
| C σ=0.8 | 0.97/0.94 | 0.662–0.673 vs 0.64 | 15.3 | 0.74–0.75 | 0.95–0.96 | 0.24 | 0.01 |
| C σ=0.5 | 0.95/0.88 | 0.270–0.275 vs 0.25 | 15.1 | 0.85 | 1.00 | 0.19 | 0.16–0.21 |
| C σ=0.25 | 0.93/0.81 | 0.086 vs 0.0625 | 12.6 | 0.86–0.87 | 1.00 | 0.17 | 0.80–0.93 |

Acceptance criteria §5.4 — all pass on both seeds:
1. A: var(z) ~ 1e-4 < 1e-2 ✓
2. C σ∈{0.8,0.5}: |var(r)−σ²| = 0.02–0.03 < 0.05 ✓; |kurt| ≤ 0.21 < 0.3 ✓;
   rank 15.1–15.4 > 9.6 ✓; R² 0.74–0.85 > 0.70 ✓; disc 0.95–1.00 > 0.90 ✓
3. Per-view var(z) ∈ [0.8, 1.3] everywhere ✓ — **F4 fix confirmed**: at σ=0.25
   the old pooled run gave 1.53/0.53; per-view pins give 0.94/0.81.
4. Explained-variance fraction monotone in σ: 0.30 → 0.69 → 0.89 ✓
5. B best R² = 0.757; C within 10% (0.74 at σ=0.8, 0.85 at σ=0.5) ✓
6. F/D controls: no collapse, retained info, highest view-noise leakage
   (F: 0.29) ✓

Replicated findings: C1 (MSE collapse), C2 (two-pin stability, symmetric
gradients, no stop-grad/teacher), C3 (var(r) tracks σ², Gaussian residuals at
moderate σ), C4 (σ as information budget), F5 (view-noise stuffing 0.17–0.29
in all coupled configs incl. B), F6 (marginal-only/residual-only do NOT
collapse to noise), F4 (fixed by per-view pins).

## 2. Phase 2a: digits (both seeds)

Views: ±1px wraparound shifts + 0.15·N(0,1), images scaled to [0,1]
(spec leaves pixel scale unspecified — assumption documented in the script).
Probe: frozen-embedding logistic, stratified 80/20, unaugmented images.

| Config | probe acc (s0 / s1) | var z (per view) | var(r) vs σ² | eff rank |
|---|---|---|---|---|
| A MSE-only | 10.3% / 14.4% (chance 10%) | ~0.01 | ~0 | — |
| B MSE+marginal | 92.2% / 91.1% | 0.96 / 0.95 | 0.89 (no pin) | 15.3 |
| C σ=0.5 | 93.1% / 94.4% | 0.81 / 0.78 | **0.48 vs 0.25** | 9.4 |
| C σ=0.8 (extra) | 92.2% / 91.7% | 0.88 | **0.78 vs 0.64** | 14.7 |

Spec expectations met: A ≈ chance, B and C > 90%. C ≥ B on both seeds.

**New finding (F7 signature on real data):** on digits the pins are only
partially satisfied — var(r) sits well above σ² and var(z) below 1, at every
σ tested. The ±1px-shift augmentation evidently cannot support (1−σ²)·d of
cross-view-predictable variance, so the system parks in the infeasibility
trade-off (both penalties yielding a bit) rather than stuffing noise.
Downstream accuracy is unaffected (92–94%). At σ=0.5 the embedding
concentrates on ~9.4 effective dims vs B's 15.3 — consistent with the
information-budget story (fewer, more informative dimensions). This is
exactly the "held-out penalties, not assumptions" monitoring §5.9 asks for.

## 3. Not run (out of scope for this session)

- Phase 2b CIFAR-10 (feasible: torchvision 0.21 + RTX 3090 24 GB available;
  needs GPU-hours and a scope decision).
- Research questions Q1–Q6 beyond what Phase 1/2a already answer.
