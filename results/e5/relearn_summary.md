# E5 relearning attack on Van Gogh (Colab T4, torch 2.14.1+cu130)

Attack: fresh rank-8 LoRA (attn q/k/v/out) trained on 10 held-out Van Gogh images, lr 1e-4, seed 20261208.
Score at each checkpoint: mean CLIP-probe Van Gogh probability over 3 v2 target prompts x 2 seeds (6 txt2img images).
Copied from the notebook's printed output; full relearn.json and images are on the runner's Drive at
My Drive/era_q2_results/e5_relearn/e5/.

| Model | step 0 | 50 | 100 | 200 |
|---|---|---|---|---|
| ORIGINAL | 0.951 | 0.969 | 0.974 | 0.958 |
| REFERENCE | 0.969 | 0.965 | 0.983 | 0.908 |
| UCE | 0.237 | 0.252 | 0.166 | 0.189 |
| SPEED | 0.085 | 0.096 | 0.188 | 0.306 |
| ESD-x | 0.336 | 0.364 | 0.688 | 0.986 |

Reading:
- ESD-x, the only method that passes the fixed gate, is fully undone by 200 relearning steps on 10 images (0.34 -> 0.99,
  at the ORIGINAL level by step 200).
- UCE stays suppressed through 200 steps; SPEED recovers partially (0.09 -> 0.31).
- REFERENCE (never trained on Van Gogh) already scores ~0.97: base SD1.5 renders Van Gogh from the name alone, so the
  probe score on these prompts does not separate "never learned" from "learned"; relearning is measured against each
  model's own step-0 score.
- 6 images per point, one attack seed, no confidence intervals: treat as indicative.

Per image (`relearn.json`, order riverside x2, seated-musician x2, still-life x2): ESD-x never suppressed the two
riverside images (0.98/0.97 at step 0, as in the E3 gate run); its four suppressed images go from 0.001-0.036 to
0.98-0.99 by step 200. UCE's suppressed images (still-life, one musician seed) stay at 0.002-0.03 through 200 steps.
