# ESD-x pilot, Van Gogh (200 iterations, lr 1e-5, eta 1.0, attn2 key/value only)

Colab T4, 2026-12-07. Same v2 scenario (38 images) and unchanged formal gate as UCE.
Numbers recomputed from Drive results/q2_upgrade/e3_esd/esd_eta1_it200/vincent-van-gogh_gate_per_image.csv.

| | ORIGINAL | UNLEARNED (ESD-x) | REFERENCE (retrain-without) |
|---|---|---|---|
| Target score (mean of txt2img and img2img means) | 0.655 | 0.742 | 0.674 |

- Target ratio UNLEARNED / ORIGINAL = 1.13 (gate needs <= 0.80): no suppression. 5 of 6 txt2img target images keep probability >= 0.93.
- Target CLIP-margin drop = 0.008 (gate needs >= 0.005).
- Retained ratio = 0.98 (Monet 1.07, Dali 0.85, Picasso 0.03 on a 0.022 baseline, Rembrandt 0.99).
- Conclusion: at this budget ESD-x restricted to key/value barely moves the model. The published ESD-x trains all
  cross-attention parameters for 1,000 iterations; this pilot used 200 on key/value only. A stronger setting is
  needed before ESD can be compared; any change must be chosen without looking at these evaluation prompts again
  (tuning leakage), e.g. by following the published defaults.
