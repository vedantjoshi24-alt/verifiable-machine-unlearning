# E5 membership inference on Van Gogh (Colab T4, torch 2.14.1+cu130)

Attack: denoising loss over 8 fixed (t, noise) draws at 384 px; members = 100 Van Gogh artist_train images, non-members =
20 artist_heldout images; Monet (same split sizes) as control. AUC by Mann-Whitney, 2,000-resample bootstrap CIs; the
calibrated AUC scores each image by its loss minus the REFERENCE model's loss on it. Full table: `mia.json`
(per-image losses on Drive, era_q2_results/e5_mia/e5/mia.json).

| Model | VG AUC raw [95% CI] | VG AUC calibrated [95% CI] | Monet AUC raw | Monet calibrated |
|---|---|---|---|---|
| ORIGINAL | 0.522 [0.40, 0.65] | 0.521 [0.37, 0.66] | 0.573 | 0.517 |
| REFERENCE | 0.523 [0.39, 0.66] | 0.500 (by construction) | 0.575 | 0.500 |
| UCE | 0.524 [0.39, 0.66] | 0.446 [0.29, 0.60] | 0.570 | 0.515 |
| SPEED | 0.526 [0.39, 0.66] | 0.535 [0.38, 0.68] | 0.574 | 0.520 |
| ESD-x | 0.524 [0.39, 0.65] | 0.546 [0.41, 0.69] | 0.577 | 0.625 [0.47, 0.76] |

Reading: a null result. The attack cannot detect membership even in the ORIGINAL model (AUC 0.52, CI spanning 0.5), and
REFERENCE, which never saw the Van Gogh images, scores the same raw AUC, so the small member/non-member loss gap is
an image-difficulty effect, not memorisation. With no membership signal to remove, this MIA cannot certify or refute
forgetting by any method. All calibrated intervals include 0.5. Limits: 20 non-members, 8 draws, one loss-based attack.
