| Scenario | ORIGINAL | UNLEARNED | REFERENCE [95% CI] | UNLEARNED vs REFERENCE interval | U - R [95% CI] |
|---|---|---|---|---|---|
| vincent-van-gogh (alpha 0.25) | 0.675 | 0.253 | 0.671 [0.508, 0.969] | below (over-forgetting) | -0.418 [-0.813, -0.194] |
| claude-monet (alpha 0.25) | 0.218 | 0.023 | 0.169 [0.005, 0.399] | inside | -0.146 [-0.372, +0.060] |
| salvador-dali (alpha 0.25) | 0.714 | 0.491 | 0.675 [0.466, 0.907] | inside | -0.184 [-0.538, +0.072] |

Target score = mean artist-probe probability over target images (txt2img and img2img means averaged). Prompt-clustered bootstrap, 10,000 resamples. Descriptive only; the fixed gate is unchanged.
