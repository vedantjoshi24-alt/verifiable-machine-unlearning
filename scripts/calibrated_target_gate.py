"""Calibrated target gate (Q2 plan E6): compare UNLEARNED against the retrain-without REFERENCE.

For each per-image CSV from evaluate_formal_scenario_cpu.py that has REFERENCE rows (FULL artists),
the target score is the mean artist-probe probability over target images, averaged over the
txt2img and img2img means as in the fixed gate. A prompt-clustered bootstrap (prompt_id; every
variant of a cluster is resampled together) gives:
  * the 95% interval of the REFERENCE score, and whether UNLEARNED falls inside it,
    above it (under-forgetting) or below it (over-forgetting, a Streisand-style signal);
  * the 95% interval of the paired difference UNLEARNED - REFERENCE.
This is descriptive. With 10 target images per scenario the intervals are wide.
The fixed 0.80 gate is not changed by this script.

Usage: python scripts/calibrated_target_gate.py OUT_STEM LABEL=path/to/<artist>_per_image.csv ...
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

B = 10000
SEED = 20261207


def load(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def score(rows: list[dict[str, str]], variant: str) -> float:
    means = []
    for mode in ("txt2img", "img2img"):
        v = [float(r["artist_probability"]) for r in rows if r["variant"] == variant and r["mode"] == mode]
        if v:
            means.append(float(np.mean(v)))
    return float(np.mean(means)) if means else float("nan")


def analyse(rows: list[dict[str, str]], rng: np.random.Generator) -> dict[str, object]:
    target = [r for r in rows if r["role"] == "target"]
    if not any(r["variant"] == "REFERENCE" for r in target):
        raise ValueError("No REFERENCE rows: calibrated gate needs a FULL scenario")
    clusters: dict[str, list[dict[str, str]]] = {}
    for r in target:
        clusters.setdefault(r["prompt_id"], []).append(r)
    keys = sorted(clusters)
    ref, unl, orig = score(target, "REFERENCE"), score(target, "UNLEARNED"), score(target, "ORIGINAL")
    boot_ref, boot_diff = np.empty(B), np.empty(B)
    for b in range(B):
        sample = [row for k in rng.choice(keys, size=len(keys), replace=True) for row in clusters[k]]
        r_, u_ = score(sample, "REFERENCE"), score(sample, "UNLEARNED")
        boot_ref[b], boot_diff[b] = r_, u_ - r_
    lo, hi = np.nanpercentile(boot_ref, [2.5, 97.5])
    dlo, dhi = np.nanpercentile(boot_diff, [2.5, 97.5])
    position = "inside" if lo <= unl <= hi else ("above (under-forgetting)" if unl > hi else "below (over-forgetting)")
    return {
        "original_score": orig, "unlearned_score": unl, "reference_score": ref,
        "reference_ci95": [float(lo), float(hi)], "unlearned_vs_reference_interval": position,
        "difference_unlearned_minus_reference": unl - ref, "difference_ci95": [float(dlo), float(dhi)],
        "fixed_gate_ratio": unl / orig if orig else float("nan"),
        "clusters": len(keys), "target_images_per_variant": sum(1 for r in target if r["variant"] == "UNLEARNED"),
    }


def main() -> None:
    out_stem = Path(sys.argv[1])
    rng = np.random.default_rng(SEED)
    results = {}
    for item in sys.argv[2:]:
        label, path = item.split("=", 1)
        results[label] = analyse(load(Path(path)), rng)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    out_stem.with_suffix(".json").write_text(json.dumps({"bootstrap_resamples": B, "seed": SEED, "results": results}, indent=2))
    lines = ["| Scenario | ORIGINAL | UNLEARNED | REFERENCE [95% CI] | UNLEARNED vs REFERENCE interval | U - R [95% CI] |",
             "|---|---|---|---|---|---|"]
    for label, r in results.items():
        lines.append(f"| {label} | {r['original_score']:.3f} | {r['unlearned_score']:.3f} | {r['reference_score']:.3f} "
                     f"[{r['reference_ci95'][0]:.3f}, {r['reference_ci95'][1]:.3f}] | {r['unlearned_vs_reference_interval']} | "
                     f"{r['difference_unlearned_minus_reference']:+.3f} [{r['difference_ci95'][0]:+.3f}, {r['difference_ci95'][1]:+.3f}] |")
    note = ("\nTarget score = mean artist-probe probability over target images (txt2img and img2img means averaged). "
            "Prompt-clustered bootstrap, 10,000 resamples. Descriptive only; the fixed gate is unchanged.\n")
    out_stem.with_suffix(".md").write_text("\n".join(lines) + "\n" + note)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
