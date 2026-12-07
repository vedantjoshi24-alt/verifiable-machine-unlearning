"""Summarize the E3 UCE erase-scale sweep: fixed formal gate plus calibrated target gate per (alpha, artist).

Usage: python scripts/summarize_alpha_sweep.py SWEEP_DIR BASELINE_DIR OUT_STEM
  SWEEP_DIR    holds alpha_<a>/<artist>_gate.json and alpha_<a>/<artist>_gate_per_image.csv (from Drive)
  BASELINE_DIR holds the alpha 0.25 formal v2 re-score: <artist>.json and <artist>_per_image.csv
Gates and thresholds are read from the reports as recorded; nothing is re-thresholded here.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("ctg", Path(__file__).with_name("calibrated_target_gate.py"))
ctg = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ctg)

FLAGS = ["target_artist_probability_reduced", "target_clip_margin_reduced", "content_preserved",
         "retained_artist_probability_preserved", "retained_artist_probability_preserved_per_artist",
         "retained_clip_margin_preserved", "image_sanity"]


def scenarios(sweep: Path, baseline: Path):
    for d in sorted(sweep.glob("alpha_*")):
        alpha = float(d.name.split("_", 1)[1])
        for rep in sorted(d.glob("*_gate.json")):
            yield alpha, rep.name[: -len("_gate.json")], rep, rep.with_name(rep.stem + "_per_image.csv")
    for rep in sorted(baseline.glob("*.json")):
        csv = rep.with_name(rep.stem + "_per_image.csv")
        if re.fullmatch(r"[a-z\-]+", rep.stem) and csv.is_file():
            yield 0.25, rep.stem, rep, csv


def main() -> None:
    sweep, baseline, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rng = np.random.default_rng(ctg.SEED)
    rows = []
    sweep_artists = {p.name[: -len("_gate.json")] for p in sweep.glob("alpha_*/*_gate.json")}
    for alpha, artist, rep, csv in scenarios(sweep, baseline):
        if artist not in sweep_artists:
            continue
        r = json.loads(rep.read_text())
        row = {"alpha": alpha, "artist": artist, **{k: r["summary"][k] for k in ("target_artist_probability_ratio", "target_clip_margin_drop", "unlearned_dino_content", "retained_artist_probability_ratio")},
               "failed_flags": [f for f in FLAGS if r["flags"].get(f) is False], "full_gate": bool(r["passes_parallelization_gate"])}
        q = r.get("quality_extras", {})
        row["clip_iqa_good_unlearned_txt2img"] = q.get("target|UNLEARNED|txt2img", {}).get("clip_iqa_good_mean")
        if csv.is_file():
            c = ctg.analyse(ctg.load(csv), rng)
            row.update(reference_score=c["reference_score"], unlearned_score=c["unlearned_score"],
                       reference_ci95=c["reference_ci95"], calibrated_position=c["unlearned_vs_reference_interval"])
        rows.append(row)
    rows.sort(key=lambda x: (x["artist"], x["alpha"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rows, indent=2))
    lines = ["| Artist | alpha | target ratio | CLIP drop | DINO content | retained ratio | CLIP-IQA (U, txt2img) | full gate | failed flags | vs REFERENCE |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        iqa = f"{x['clip_iqa_good_unlearned_txt2img']:.2f}" if x["clip_iqa_good_unlearned_txt2img"] is not None else "n/a"
        lines.append(f"| {x['artist']} | {x['alpha']} | {x['target_artist_probability_ratio']:.3f} | {x['target_clip_margin_drop']:.3f} | "
                     f"{x['unlearned_dino_content']:.3f} | {x['retained_artist_probability_ratio']:.3f} | {iqa} | "
                     f"{'PASS' if x['full_gate'] else 'fail'} | {', '.join(x['failed_flags']) or '-'} | {x.get('calibrated_position', 'n/a')} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
