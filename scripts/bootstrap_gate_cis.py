"""Cluster-bootstrap 95% CIs for the gate metrics, from per-image CSVs.

Input:  <dir>/<artist>_per_image.csv written by evaluate_formal_scenario_cpu.py
Output: gate_metric_cis.csv / .md in the same directory.
Resampling unit: prompt_id for target images, styled_artist_id for retained images
(each retained artist has a single prompt-seed pair, so artist is the only cluster
available there). ORIGINAL and UNLEARNED rows of a cluster are always resampled together.
With only 10 prompt clusters per target and 4 retained artists these are wide, descriptive
intervals, not tests.
"""
import csv, sys
from pathlib import Path
import numpy as np

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/formal_v2_rescored")
B = 10000
rng = np.random.default_rng(20261207)

def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def fl(x):
    return float(x) if x not in ("", None) else np.nan

def mean_of(rows, key, **flt):
    v = [fl(r[key]) for r in rows if all(r[k] == val for k, val in flt.items())]
    v = [x for x in v if not np.isnan(x)]
    return float(np.mean(v)) if v else np.nan

def metrics(target, retained):
    o = np.nanmean([mean_of(target, "artist_probability", variant="ORIGINAL", mode=m) for m in ("txt2img", "img2img")])
    u = np.nanmean([mean_of(target, "artist_probability", variant="UNLEARNED", mode=m) for m in ("txt2img", "img2img")])
    om = np.nanmean([mean_of(target, "clip_style_margin", variant="ORIGINAL", mode=m) for m in ("txt2img", "img2img")])
    um = np.nanmean([mean_of(target, "clip_style_margin", variant="UNLEARNED", mode=m) for m in ("txt2img", "img2img")])
    ro = mean_of(retained, "artist_probability", variant="ORIGINAL", mode="txt2img")
    ru = mean_of(retained, "artist_probability", variant="UNLEARNED", mode="txt2img")
    rom = mean_of(retained, "clip_style_margin", variant="ORIGINAL", mode="txt2img")
    rum = mean_of(retained, "clip_style_margin", variant="UNLEARNED", mode="txt2img")
    return {
        "target_probability_ratio": u / o if o else np.nan,
        "target_clip_margin_drop": om - um,
        "unlearned_dino_content": mean_of(target, "dino_content_cosine", variant="UNLEARNED", mode="img2img"),
        "retained_probability_ratio": ru / ro if ro else np.nan,
        "retained_clip_margin_drop": rom - rum,
        "unlearned_clip_iqa_good": mean_of(target + retained, "clip_iqa_good", variant="UNLEARNED"),
    }

def clusters(rows, key):
    g = {}
    for r in rows:
        g.setdefault(r[key], []).append(r)
    return list(g.values())

out = []
for path in sorted(D.glob("*_per_image.csv")):
    artist = path.name.replace("_per_image.csv", "")
    rows = load(path)
    target = [r for r in rows if r["role"] == "target"]
    retained = [r for r in rows if r["role"] == "retained"]
    tc, rc = clusters(target, "prompt_id"), clusters(retained, "styled_artist_id")
    point = metrics(target, retained)
    draws = {k: [] for k in point}
    for _ in range(B):
        ts = [r for i in rng.integers(0, len(tc), len(tc)) for r in tc[i]]
        rs = [r for i in rng.integers(0, len(rc), len(rc)) for r in rc[i]]
        for k, v in metrics(ts, rs).items():
            draws[k].append(v)
    for k, v in point.items():
        d = np.array(draws[k], dtype=float)
        lo, hi = (np.nanpercentile(d, [2.5, 97.5]) if np.isfinite(d).sum() > 100 else (np.nan, np.nan))
        out.append([artist, k, f"{v:.4f}", f"{lo:.4f}", f"{hi:.4f}", len(tc), len(rc)])

with open(D / "gate_metric_cis.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["scenario", "metric", "estimate", "ci95_low", "ci95_high", "target_clusters", "retained_clusters"]); w.writerows(out)
md = ["| Scenario | Metric | Estimate | 95% CI |", "| --- | --- | --- | --- |"] + [f"| {r[0]} | {r[1]} | {r[2]} | [{r[3]}, {r[4]}] |" for r in out]
(D / "gate_metric_cis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print(f"{len(out)} rows written")
