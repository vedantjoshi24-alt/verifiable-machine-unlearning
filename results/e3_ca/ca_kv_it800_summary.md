# Concept Ablation (CA) on Van Gogh (attn2 k/v, 800 iterations, lr 2e-6)

Approximates the Kumari et al. (ICCV 2023) cross-attention setting (100 steps x batch 8 at lr 2e-6 per sample) as 800
single-sample steps. Trained, generated and scored in one Kaggle T4 session (62 min training); the 38-image v2 scenario
and formal gate are unchanged; torch 2.11.0+cu130, transformers 5.17.0. Scenario manifest sha256 9c990df5...68bf8.
Per-image CSV: `ca_kv_it800_vincent-van-gogh_gate_per_image.csv` (re-scoring it reproduces the gate ratio 1.1367 exactly).
Calibrated position: `ca_kv_it800_calibrated.md`.

| Metric | Value | Threshold | Pass |
|---|---|---|---|
| target probability ratio | 1.137 | <= 0.80 | no |
| target CLIP margin drop | 0.0005 | >= 0.005 | no |
| DINO content (U / O) | 0.649 / 0.648 | >= 0.45, drop <= 0.15 | yes |
| retained ratio (aggregate) | 1.078 | >= 0.70 | yes |
| per-artist retention | Monet 0.97, Rembrandt 1.00, Dali 1.40 (Picasso below the 0.10 baseline floor) | >= 0.70 | yes |
| retained CLIP drop | 0.0008 | <= 0.05 | yes |
| image sanity | no failures | | yes |
| **formal gate** | **FAIL** (no suppression) | | |

Calibrated target gate: UNLEARNED 0.767 vs REFERENCE 0.671 [0.508, 0.969] -> inside; U - R = +0.096 [+0.006, +0.185].
The unlearned model is slightly *more* Van Gogh-like than the reference, so "inside the reference interval" here reflects
the reference's own residual Van Gogh score, not successful forgetting.

Notes:
- Every txt2img target image stays at 0.95-0.99 Van Gogh probability; the only movement is in img2img, where it goes up.
- Image quality is unchanged (txt2img CLIP-IQA sharp 0.53 vs 0.62 ORIGINAL; img2img 0.39 vs 0.39).
- Only the published-style setting was run; nothing was tuned on the evaluation prompts. One run, 10 target images.

Comparison on Van Gogh: UCE fails at every alpha; SPEED fails per-artist retention (Dali 0.46); CA leaves the style
untouched; ESD-x is the only method that passes the full fixed gate.
