# blood-lm — spinorlm

A character-level GPT **written entirely in [Blood](https://bloodfolio.com) (toolchain 0.0.26)**:
a looped, bilinear "spinor" variant of the clotgpt design, plus a diffusion-style denoiser mode
where the loop performs iterative refinement.

`spinorlm/` is a fork of [ksturtzkopf/clotgpt](https://github.com/ksturtzkopf/clotgpt)
(MIT, commit `d37671a`) — same 12-op autograd tape with hand-written VJPs, same transparent
layout — extended with:

- **Bilinear S³ local fields** — the MLP becomes an activation-free elementwise bilinear
  (`.Mul` op added to the tape: forward + hand-written VJP), per the
  [evaccorp/spinor_loop_transformer](https://github.com/evaccorp/spinor_loop_transformer) recipe.
- **Weight-tied looping** (`--loop-r`, input injection; R ∈ {1, 3, 6}).
- **σ-blind denoiser mode** (`--diffusion`): train on randomly corrupted inputs with same-position
  clean targets; at inference the loop *is* the refinement stack (argmax re-input, optional
  re-noising `--renoise`, confidence freezing); extended SPINLM01 checkpoint format
  (7-value shape, bilinear-aware weight count).

## Layout

```
workspace.blood        workspace: members = ["spinorlm"]
spinorlm/              the package (model/ kernels, graph, checkpoint; training/; eval/; tests)
spinorlm/LICENSE       upstream clotgpt MIT notice (preserved)
out_e0_r3,r6/          AR baseline (E0) receipts: loss.csv, eval.csv
out_s3_r3,r6/          bilinear S³ receipts (the A/B against E0)
out_diff,r1/,out_probe denoiser-mode receipts
out_sweep/             pass-sweep CSVs (5 seeds × 8 passes × {R3,R1} × {30%,50%} ± renoise) + recovery.svg
vendor/                gitignored reference clones (clotgpt, bloodspark) — NOT required to build
```

## Build & run

Requires the Blood toolchain 0.0.26 (no pre-1.0 backward compatibility).

```bash
blood run spinorlm.main train     --help   # fit a char-level model to a text file
blood run spinorlm.main sample    --help   # write text with a trained model
blood run spinorlm.main plot      --help   # loss / attention / surprise as SVG
blood run spinorlm.main compare   --help   # set a run beside nanoGPT's
blood run spinorlm.main refine    --help   # corrupt a line and refine it back
blood run spinorlm.main sweep     --help   # per-pass recovery CSVs over refinement passes
blood run spinorlm.main sweep-plot --help  # recovery + freezing curves as SVG
```

Corpus: tiny Shakespeare — copy `data/tinyshakespeare.txt` (or fetch via clotgpt's
`fetch_shakespeare.sh` in the vendored clone) into `spinorlm/data/shakespeare_char/input.txt`.

## Results (receipts in-tree, csv)

- **AR ordering reproduces at toy scale:** bilinear S³ beats the E0 AR baseline at matched loop
  depth — margins −0.106 / −0.155 nats at R=3 / R=6 (`out_e0_*/eval.csv` vs `out_s3_*/eval.csv`).
  Toy-scale caveat: part of the bilinear win is capacity (+31% params); the matched-budget rerun is
  the discriminating experiment and has not been run.
- **Denoiser mode works end to end** (train → corrupt → refine → recover, pure Blood,
  `out_diff*/`), but the **pass sweep saturates in one effective pass** (`out_sweep/`):
  pass 1's argmax does all the recovery (~15% of corrupted positions), freezing completes by pass 2,
  passes 3–8 are identity, and the R=3 internal loop does not beat the matched-param R=1 control
  per pass. Refinement is mode-seeking contraction: entering CE 3.19–3.44 nats (better than the
  4.174 uniform baseline) degrades to 4.55–5.12 after the model's own argmax rewrite — the fixed
  point is the mode, not the clean line.
- Denoising CE (val 1.472) is **not comparable** to autoregressive bpc — targets include easy
  uncorrupted positions.

## scalpel (weight-space surgery toolkit)

`scalpel/` is a second workspace member: gradient-free weight-editing and
activation-gating primitives (SCALPEL M1+M2).

- **M1 `scalpel/linalg.blood`** — f64 row-major dense linear algebra:
  covariance (ddof=1), Cholesky solve, ridge normal equations, power
  iteration + deflation, Gram-Schmidt. 6 numpy-golden tests.
- **M2 `scalpel/manifold.blood`** — unsupervised manifold gate over captured
  residual states: top-k PCA axes (power iteration + deflation), two-sided
  subspace-energy envelope, whitened in-span Mahalanobis (top-k only — a full
  inverse amplifies noise directions on strongly low-rank data), residual-norm
  ceiling, and two-sided rms (matched-norm gaussians are too uniform and fail
  the floor). Thresholds = the calibration split's per-metric envelope
  (resid ceiling skips its two largest outliers). Includes the three
  adversarial decoy builders: norm-matched orthogonal, RMS-matched Gaussian,
  cross-position permutation.
- **M2 substrate adapter `spinorlm/capture.blood`** — residual-stream capture
  from a trained checkpoint via public tape node values (no forward-pass
  changes), and `spinorlm/capture_tests.blood` — the M2 receipt: structured
  blob unit gate, plus the real-model run (trained R=3 denoiser, tiny-shakespeare
  windows, single-position states, interleaved fit/calibrate/holdout split):
  clean holdout pass >= 90% and all 60 adversarial decoys rejected at exactly
  0.0 rate at k=32.
- **M3+M4 edits & verification** — `spinorlm/edit_tests.blood`: null-space-first
  Stage-1 edit (rank-1 delta on the last block's mlp c_proj, input direction in
  the null space of canary gate activations, write direction = a normalized wte
  row): target token suppressed +7.73 nats at |delta|=0.3 with val drift 0.00
  and canary recovery drop 0.00 at every swept delta.
- **M5 decision head** — `scalpel/decision.blood` + `spinorlm/head_tests.blood`:
  logistic heads trained in Blood (GD on cross-entropy) over captured states,
  labels derived from the substrate: Q1 "corrupted?" AUC 1.00 (norm 0.47),
  Q2 "late position?" AUC 1.00 (norm 0.40); confidence-gate coverage asserted.
  Honest negative: passage-half AUC 0.54 (content identity weakly encoded). `spinorlm/verify_tests.blood`:
  byte-exact encode/decode round-trip, single-param edit isolation, byte-exact
  rollback, and bit-for-bit reload parity.

## Credits & licenses

- [clotgpt](https://github.com/ksturtzkopf/clotgpt) — design base, MIT (`spinorlm/LICENSE`).
- [bloodspark](https://github.com/gl00mt1t4n/bloodspark) — reference clone under `vendor/`, MIT.
- [nanoGPT](https://github.com/karpathy/nanoGPT) — comparison baseline (`eval/nanogpt.py`).
- tiny Shakespeare corpus — public domain.
- This repo: MIT (see `LICENSE`).
