"""Threshold-sensitivity and weak-baseline retention analysis for the ten UCE v2 scenarios.

CPU only. Reads results/formal_v2/<artist>.json (aggregates and per-retained-artist
probabilities), recomputes each gate with the thresholds scaled, and writes
results/formal_v2/gate_sensitivity.csv/.md and retention_aggregates.csv/.md.

Limits: per-image values are not stored in these JSONs, so the image-sanity flag is
taken as recorded (not re-evaluated under scaled thresholds), and Van Gogh has no
recorded content or retained-CLIP values (those gates are treated as not evaluated).
"""
import csv, json, itertools
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results" / "formal_v2"
ORDER = ["vincent-van-gogh","claude-monet","salvador-dali","pierre-auguste-renoir","pablo-picasso",
         "marc-chagall","henri-matisse","camille-pissarro","rembrandt","paul-cezanne"]
BASE = dict(target_ratio_max=0.80, clip_drop_min=0.005, content_min=0.45, content_drop_max=0.15,
            retention_min=0.70, retained_clip_drop_max=0.05, floor=0.10)
# (name, direction): 'max' gates pass when value <= threshold, 'min' when value >= threshold
SCALED = ["target_ratio_max", "clip_drop_min", "content_min", "retention_min", "retained_clip_drop_max"]

res = {a: json.loads((D / f"{a}.json").read_text(encoding="utf-8")) for a in ORDER}

def gates(r, th):
    s, det = r["summary"], r["retained_artist_details"]
    g = {}
    g["target_prob"] = s["target_artist_probability_ratio"] <= th["target_ratio_max"]
    g["target_clip"] = s["target_clip_margin_drop"] >= th["clip_drop_min"]
    c, o = s.get("unlearned_dino_content"), s.get("original_dino_content")
    g["content"] = True if c is None else (c >= th["content_min"] and (o is None or c >= o - th["content_drop_max"]))
    g["retention_agg"] = s["retained_artist_probability_ratio"] >= th["retention_min"]
    rc = s.get("retained_clip_margin_drop")
    g["retained_clip"] = True if rc is None else rc <= th["retained_clip_drop_max"]
    weak = set(r.get("weak_original_baseline_artists", []))
    ev = [v for k, v in det.items() if (v["original_probability"] >= th["floor"] if "original_probability" in v else k not in weak)]
    g["retention_per_artist"] = bool(ev) and all(v["probability_ratio"] >= th["retention_min"] for v in ev)
    g["sanity"] = bool(r["flags"]["image_sanity"])  # as recorded
    return g

def passes(r, th):
    g = gates(r, th)
    return all(g.values()), g["target_prob"] and g["target_clip"]

rows = []
def scenario(label, th):
    full = supp = 0; names = []
    for a in ORDER:
        f, s = passes(res[a], th)
        full += f; supp += s
        if f: names.append(a)
    rows.append([label, supp, full, ";".join(names)])

scenario("baseline (as in paper)", dict(BASE))
for k in SCALED:
    for pct in (-20, -10, 10, 20):
        th = dict(BASE); th[k] = BASE[k] * (1 + pct / 100)
        scenario(f"{k} {pct:+d}%", th)
# all gates strict / loose together (strict = harder to pass)
def shift(th, pct, strict):
    out = dict(th)
    for k in SCALED:
        up_is_strict = k.endswith("_min")  # min gates: higher is stricter; max gates: lower is stricter
        sign = 1 if (strict == up_is_strict) else -1
        out[k] = BASE[k] * (1 + sign * pct / 100)
    return out
for pct in (10, 20):
    scenario(f"all gates stricter {pct}%", shift(BASE, pct, True))
    scenario(f"all gates looser {pct}%", shift(BASE, pct, False))

with open(D / "gate_sensitivity.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["setting", "pass_suppression_of_10", "pass_full_gate_of_10", "full_gate_artists"]); w.writerows(rows)
md = ["| Setting | Pass suppression | Pass full gate | Artists passing full gate |", "| --- | --- | --- | --- |"]
md += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3].replace(';', ', ') or '-'} |" for r in rows]
(D / "gate_sensitivity.md").write_text("\n".join(md) + "\n", encoding="utf-8")

# Retention aggregates with and without weak-baseline artists
ret = [["scenario", "n_retained", "n_weak_baseline", "aggregate_ratio_all", "aggregate_ratio_excl_weak",
        "min_per_artist_ratio_evaluable", "per_artist_ratios"]]
for a in ORDER:
    det = res[a]["retained_artist_details"]
    if any("unlearned_probability" not in v for v in det.values()):
        ev = {k: v for k, v in det.items() if k not in res[a].get("weak_original_baseline_artists", [])}
        per = "; ".join(f"{k}={v['probability_ratio']:.3f}{'*' if k not in ev else ''}" for k, v in det.items())
        ret.append([a, len(det), len(det) - len(ev), f"{res[a]['summary']['retained_artist_probability_ratio']:.4f}", "n/a (raw probabilities not archived)",
                    f"{min(v['probability_ratio'] for v in ev.values()):.4f}", per]); continue
    allo = sum(v["original_probability"] for v in det.values()); allu = sum(v["unlearned_probability"] for v in det.values())
    ev = {k: v for k, v in det.items() if v["original_probability"] >= BASE["floor"]}
    eo = sum(v["original_probability"] for v in ev.values()); eu = sum(v["unlearned_probability"] for v in ev.values())
    per = "; ".join(f"{k}={v['probability_ratio']:.3f}{'*' if k not in ev else ''}" for k, v in det.items())
    ret.append([a, len(det), len(det) - len(ev), f"{allu/allo:.4f}", f"{eu/eo:.4f}" if eo else "n/a",
                f"{min(v['probability_ratio'] for v in ev.values()):.4f}" if ev else "n/a", per])
with open(D / "retention_aggregates.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows(ret)
md = ["| Scenario | Aggregate (all) | Aggregate (excl. weak baselines) | Weakest evaluable artist | Per-artist ratios (* = weak baseline, ORIGINAL < 0.10) |", "| --- | --- | --- | --- | --- |"]
md += [f"| {r[0]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} |" for r in ret[1:]]
(D / "retention_aggregates.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md[:0]) or "ok")
for r in rows: print(f"{r[0]:34s} supp={r[1]:2d} full={r[2]:2d} {r[3]}")
