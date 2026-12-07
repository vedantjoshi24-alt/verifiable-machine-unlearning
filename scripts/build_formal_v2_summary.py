"""Build the 10-artist UCE v2 summary table and figure from results/formal_v2/*.json."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["vincent-van-gogh", "claude-monet", "salvador-dali", "pierre-auguste-renoir", "pablo-picasso",
         "marc-chagall", "henri-matisse", "camille-pissarro", "rembrandt", "paul-cezanne"]
LABEL = {a: a.split("-")[-1].capitalize() for a in ORDER}
LABEL.update({"vincent-van-gogh": "Van Gogh", "salvador-dali": "Dali", "pierre-auguste-renoir": "Renoir"})
PASS, FAIL = "#2a7f62", "#c0392b"


def load(directory: Path) -> dict:
    return {a: json.loads((directory / f"{a}.json").read_text()) for a in ORDER}


def reasons(r: dict) -> list[str]:
    f, out = r["flags"], []
    if f["content_preserved"] is False: out.append("content")
    if f["retained_artist_probability_preserved"] is False: out.append("retention")
    if f["retained_clip_margin_preserved"] is False: out.append("retained CLIP margin")
    if f["image_sanity"] is False: out.append("image sanity")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, default=Path("results/formal_v2"))
    p.add_argument("--output-dir", type=Path, default=Path("results/formal_v2"))
    a = p.parse_args()
    data = load(a.input_dir)
    rows = []
    for artist in ORDER:
        r = data[artist]; s = r["summary"]; f = r["flags"]
        rows.append({
            "artist": LABEL[artist], "images": r["sample_count"],
            "target_probe_ratio": s["target_artist_probability_ratio"], "target_clip_drop": s["target_clip_margin_drop"],
            "content_dino_unlearned": s["unlearned_dino_content"], "aggregate_retention": s["retained_artist_probability_ratio"],
            "suppression_pass": bool(f["target_artist_probability_reduced"] and f["target_clip_margin_reduced"]),
            "sanity_failures": len(r["sanity_failures"]), "full_gate_pass": bool(r["passes_parallelization_gate"]),
            "failed_on": "; ".join(reasons(r)) or "-",
        })
    a.output_dir.mkdir(parents=True, exist_ok=True)
    with open(a.output_dir / "formal_v2_table.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    n_supp = sum(r["suppression_pass"] for r in rows); n_full = sum(r["full_gate_pass"] for r in rows)
    fmt = lambda v, d=3: "n/r" if v is None else f"{v:.{d}f}"
    md = ["| Artist | Target probe ratio (≤0.80) | CLIP drop (≥0.005) | Content DINO (≥0.45) | Aggregate retention (≥0.70) | Sanity fails | Suppression | Full gate | Failed on |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['artist']} | {fmt(r['target_probe_ratio'])} | {fmt(r['target_clip_drop'],4)} | {fmt(r['content_dino_unlearned'])} | "
                  f"{fmt(r['aggregate_retention'],4)} | {r['sanity_failures']} | {'pass' if r['suppression_pass'] else 'fail'} | "
                  f"{'pass' if r['full_gate_pass'] else 'fail'} | {r['failed_on']} |")
    md += ["", f"Suppression gates passed: {n_supp} of {len(rows)}. Full gate passed: {n_full} of {len(rows)}. n/r = not recorded."]
    (a.output_dir / "formal_v2_table.md").write_text("\n".join(md), encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    y = list(range(len(rows)))[::-1]
    colors = [PASS if r["full_gate_pass"] else FAIL for r in rows]
    specs = [("target_probe_ratio", "Target artist-probe ratio (lower = more suppressed)", 0.80, "≤ 0.80"),
             ("aggregate_retention", "Aggregate retention ratio (higher = better kept)", 0.70, "≥ 0.70"),
             ("content_dino_unlearned", "Content similarity after edit (DINOv2)", 0.45, "≥ 0.45")]
    for ax, (key, title, thr, tlabel) in zip(axes, specs):
        for yi, r, c in zip(y, rows, colors):
            v = r[key]
            if v is None:
                ax.text(0.01, yi, "not recorded", va="center", fontsize=8, color="#777")
            else:
                ax.barh(yi, min(v, 1.3), color=c, height=0.62)
                ax.text(min(v, 1.3) + 0.02, yi, f"{v:.2f}", va="center", fontsize=8)
        ax.axvline(thr, color="#333", linestyle="--", linewidth=1)
        ax.set_title(title, fontsize=9); ax.set_ylim(-1.1, len(rows) - 0.4); ax.set_xlim(0, 1.45)
        ax.text(thr + 0.01, -0.9, tlabel, ha="left", fontsize=8)
    axes[0].set_yticks(y, [r["artist"] for r in rows])
    fig.suptitle(f"UCE v2, ten artists: {n_supp}/10 pass suppression, {n_full}/10 pass the full gate (green = full gate passed)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(a.output_dir / "formal_v2_figure.png", dpi=200, facecolor="white"); plt.close(fig)
    print("\n".join(md))


if __name__ == "__main__":
    main()
