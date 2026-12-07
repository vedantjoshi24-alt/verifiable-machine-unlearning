# ESD-x with published defaults on Van Gogh (attn2 q/k/v/out, 1,000 iterations, lr 1e-5, eta 1.0)

Trained iterations 1-900 on Colab T4 and resumed 900-1000 on a Kaggle T4 from the saved checkpoint (same code, config hash
and RNG state). The 38-image v2 scenario and formal gate are unchanged; torch 2.11.0+cu130, transformers 5.17.0.
Per-image CSV: `esd_xattn_it1000_vincent-van-gogh_gate_per_image.csv`. Calibrated position: `esd_xattn_it1000_calibrated.md`.

| Metric | Value | Threshold | Pass |
|---|---|---|---|
| target probability ratio | 0.567 | <= 0.80 | yes |
| target CLIP margin drop | 0.028 | >= 0.005 | yes |
| DINO content (U / O) | 0.723 / 0.648 | >= 0.45, drop <= 0.15 | yes |
| retained ratio (aggregate) | 0.908 | >= 0.70 | yes |
| per-artist retention | Monet 0.91, Rembrandt 0.92, Dali 0.93 (Picasso below the 0.10 baseline floor) | >= 0.70 | yes |
| retained CLIP drop | 0.008 | <= 0.05 | yes |
| image sanity | no failures | | yes |
| **formal gate** | **PASS** | | |

Calibrated target gate: UNLEARNED 0.382 vs REFERENCE 0.671 [0.508, 0.969] -> below (over-forgetting); U - R = -0.289 [-0.653, +0.016],
so the difference interval still includes zero, unlike SPEED (0.227) and UCE.

Notes:
- Suppression is uneven across prompts: still-life and one seated-musician seed fall to ~0.00, while both riverside-evening seeds stay at 0.96-0.99.
- Unlearned txt2img target images lose sharpness (CLIP-IQA sharp 0.20 vs 0.62 ORIGINAL); img2img quality does not drop.
- The 200-iteration kv-only pilot (`esd_pilot_van_gogh.md`) did not suppress at all (ratio 1.13). Only the published defaults were run; nothing was tuned on the evaluation prompts.
- One run, 10 target images; see the E3 UCE sweep note on run-to-run variation.

Comparison on Van Gogh: ESD-x is the only method so far that passes the full fixed gate here (UCE fails at every alpha; SPEED fails per-artist retention on Dali 0.46), at the cost of weaker and less uniform suppression than SPEED.
