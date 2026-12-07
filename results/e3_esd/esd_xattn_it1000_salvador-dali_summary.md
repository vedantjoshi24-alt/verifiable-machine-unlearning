# ESD-x with published defaults on Dali (attn2 q/k/v/out, 1,000 iterations, lr 1e-5, eta 1.0)

Same setting that passed on Van Gogh, trained from scratch in one Kaggle T4 session (82 min training); 38-image v2
scenario and formal gate unchanged; torch 2.11.0+cu130, transformers 5.17.0. Delta uce_6b2e8e474181dff0. Scenario
manifest sha256 6fe608f4...1cce4a. Per-image CSV: `esd_xattn_it1000_salvador-dali_gate_per_image.csv` (re-scoring it
reproduces the gate ratio 0.6600 exactly). Calibrated position: `esd_xattn_it1000_salvador-dali_calibrated.md`.

| Metric | Value | Threshold | Pass |
|---|---|---|---|
| target probability ratio | 0.660 | <= 0.80 | yes |
| target CLIP margin drop | 0.029 | >= 0.005 | yes |
| DINO content (U / O) | 0.676 / 0.660 | >= 0.45, drop <= 0.15 | yes |
| retained ratio (aggregate) | 0.817 | >= 0.70 | yes |
| per-artist retention | Chagall **0.13**, Matisse 0.98, Rembrandt 0.97 (Picasso below the 0.10 baseline floor) | >= 0.70 | **no** |
| retained CLIP drop | 0.017 | <= 0.05 | yes |
| image sanity | no failures | | yes |
| **formal gate** | **FAIL** (per-artist retention: Chagall 0.13) | | |

Calibrated target gate: UNLEARNED 0.470 vs REFERENCE 0.710 [0.543, 0.910] -> below (over-forgetting);
U - R = -0.240 [-0.369, -0.120], so unlike Van Gogh the difference interval excludes zero.

Notes:
- Chagall, the closest dreamlike/surrealist neighbour among the retained artists, collapses (0.43 -> 0.05): severe
  collateral forgetting, much stronger than Monet's Renoir (0.67).
- txt2img suppression is broad (0.07-0.59), but img2img mostly survives (rocket 0.87/0.80, one astronaut 0.70).
- Unlearned txt2img target quality drops (CLIP-IQA sharp 0.37 vs 0.58 ORIGINAL) and retained images also lose
  quality (0.20 vs 0.37).
- One run, published defaults, nothing tuned on the evaluation prompts.

ESD-x across three artists: passes on Van Gogh; on Monet and Dali it suppresses the target but fails per-artist
retention on the nearest stylistic neighbour (Renoir 0.67, Chagall 0.13).
