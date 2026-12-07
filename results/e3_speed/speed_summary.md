# SPEED on Van Gogh, Monet, Dali (threshold 0.1, N_A 10, r 1; attn2 value only)

Colab T4, 2026-12-07; same v2 scenarios and formal gate thresholds as UCE. Recomputed locally from the per-image CSVs
(compact copies here; full CSVs and gate JSONs on Drive results/q2_upgrade/e3_speed/speed_default/).

| Artist | target ratio (<=0.80) | CLIP drop (>=0.005) | DINO content U / O | retained ratio (>=0.70) | per-artist retention (>=0.70, baseline >=0.10) | sanity | vs REFERENCE 95% CI |
|---|---|---|---|---|---|---|---|
| Van Gogh | 0.227 | 0.029 | 0.638 / 0.646 | 0.851 | fails: Dali 0.46 (Monet 0.89, Rembrandt 1.00) | ok | below (over-forgetting) |
| Monet | 0.034 | 0.026 | 0.681 / 0.649 | 0.838 | fails: Renoir 0.54 (Cezanne 0.84, Van Gogh 1.11) | ok | inside |
| Dali | 0.742 | 0.029 | 0.673 / 0.655 | 0.858 | fails: Chagall 0.54 (Matisse 0.88, Rembrandt 0.97) | ok | inside |

Compared with UCE alpha 0.25: SPEED suppresses Van Gogh more (0.23 vs 0.37), keeps aggregate retention higher
(0.85 vs 0.70), and has no image-sanity failure; but every SPEED scenario fails per-artist retention on one
stylistically close artist, where UCE alpha 0.25 passed Dali fully. Each scenario has 10 target images.
