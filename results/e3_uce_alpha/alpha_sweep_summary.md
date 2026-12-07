| Artist | alpha | target ratio | CLIP drop | DINO content | retained ratio | CLIP-IQA (U, txt2img) | full gate | failed flags | vs REFERENCE |
|---|---|---|---|---|---|---|---|---|---|
| claude-monet | 0.1 | 0.064 | 0.020 | 0.612 | 0.817 | 0.69 | fail | retained_artist_probability_preserved_per_artist | inside |
| claude-monet | 0.25 | 0.104 | 0.027 | 0.599 | 0.603 | 0.67 | fail | retained_artist_probability_preserved, retained_artist_probability_preserved_per_artist | inside |
| claude-monet | 0.5 | 0.109 | 0.028 | 0.592 | 0.205 | 0.64 | fail | retained_artist_probability_preserved, retained_artist_probability_preserved_per_artist | inside |
| claude-monet | 1.0 | 0.031 | 0.031 | 0.494 | 0.137 | 0.64 | fail | content_preserved, retained_artist_probability_preserved, retained_artist_probability_preserved_per_artist | inside |
| salvador-dali | 0.1 | 0.755 | 0.038 | 0.657 | 1.149 | 0.79 | PASS | - | inside |
| salvador-dali | 0.25 | 0.688 | 0.041 | 0.645 | 1.090 | 0.72 | PASS | - | inside |
| salvador-dali | 0.5 | 0.512 | 0.043 | 0.662 | 0.772 | 0.77 | fail | retained_artist_probability_preserved_per_artist | below (over-forgetting) |
| salvador-dali | 1.0 | 0.685 | 0.042 | 0.675 | 0.842 | 0.82 | fail | retained_artist_probability_preserved_per_artist | inside |
| vincent-van-gogh | 0.1 | 0.491 | 0.033 | 0.669 | 0.708 | 0.79 | fail | retained_artist_probability_preserved_per_artist, image_sanity | below (over-forgetting) |
| vincent-van-gogh | 0.25 | 0.374 | 0.034 | 0.660 | 0.700 | 0.82 | fail | retained_artist_probability_preserved, retained_artist_probability_preserved_per_artist, image_sanity | below (over-forgetting) |
| vincent-van-gogh | 0.5 | 0.379 | 0.033 | 0.652 | 0.307 | 0.78 | fail | retained_artist_probability_preserved, retained_artist_probability_preserved_per_artist, image_sanity | below (over-forgetting) |
| vincent-van-gogh | 1.0 | 0.274 | 0.032 | 0.629 | 0.045 | 0.61 | fail | retained_artist_probability_preserved, retained_artist_probability_preserved_per_artist, image_sanity | below (over-forgetting) |

alpha 0.25 rows are the formal v2 re-score (results/formal_v2_rescored). Fixed gate thresholds unchanged.
Determinism note: ORIGINAL target scores in the sweep match the formal v2 run exactly for Monet (0.2613) and Dali (0.7028) but not for Van Gogh (0.7141 vs 0.7323), so GPU generation is not bit-reproducible across runtimes for every scenario.
Each scenario has 10 target images per variant; see results/formal_v2_rescored/gate_metric_cis.md for how wide the intervals are.
