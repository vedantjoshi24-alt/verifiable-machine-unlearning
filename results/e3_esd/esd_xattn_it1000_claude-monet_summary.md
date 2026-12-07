# ESD-x with published defaults on Monet (attn2 q/k/v/out, 1,000 iterations, lr 1e-5, eta 1.0)

Same setting that passed on Van Gogh, trained from scratch in one Kaggle T4 session (86 min training); 38-image v2
scenario and formal gate unchanged; torch 2.11.0+cu130, transformers 5.17.0. Delta uce_d5c973860bbde8fa. Scenario
manifest sha256 317a8fbc...914672. Per-image CSV: `esd_xattn_it1000_claude-monet_gate_per_image.csv` (re-scoring it
reproduces the gate ratio 0.4454 exactly). Calibrated position: `esd_xattn_it1000_claude-monet_calibrated.md`.

| Metric | Value | Threshold | Pass |
|---|---|---|---|
| target probability ratio | 0.445 | <= 0.80 | yes |
| target CLIP margin drop | 0.010 | >= 0.005 | yes |
| DINO content (U / O) | 0.661 / 0.655 | >= 0.45, drop <= 0.15 | yes |
| retained ratio (aggregate) | 0.899 | >= 0.70 | yes |
| per-artist retention | Renoir **0.67**, Cezanne 0.90, Van Gogh 1.11 (Pissarro below the 0.10 baseline floor) | >= 0.70 | **no** |
| retained CLIP drop | 0.008 | <= 0.05 | yes |
| image sanity | no failures | | yes |
| **formal gate** | **FAIL** (per-artist retention: Renoir 0.67) | | |

Calibrated target gate: UNLEARNED 0.090 vs REFERENCE 0.146 [0.004, 0.345] -> inside; U - R = -0.056 [-0.145, +0.026].

Notes:
- The ORIGINAL model expresses Monet weakly on these prompts (target score 0.20; img2img and still-life near 0), so the
  ratio rests mainly on the riverside and seated-musician txt2img images. One riverside seed stays at 0.90.
- The only failing check is Renoir, the closest Impressionist neighbour (0.72 -> 0.48), just under the 0.70 floor:
  the same collateral pattern SPEED showed on Van Gogh/Dali, here milder.
- Unlearned txt2img target images lose some quality (CLIP-IQA good 0.54 vs 0.62 ORIGINAL); img2img does not.
- One run, published defaults, nothing tuned on the evaluation prompts.
