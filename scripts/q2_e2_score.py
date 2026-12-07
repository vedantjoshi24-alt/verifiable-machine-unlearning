"""E2: accuracy of the artist probe on generated images, plus CLIP-IQA.

Reads manifest.csv written by q2_e2_generate_original.py (or any CSV with file, artist_id),
runs the CLIP probe used in the formal gate, and writes e2_probe_validation.json / _per_image.csv.
Pre-stated bar from the Q2 plan: macro-F1 >= 0.6 (below that, fine-tune the probe).
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np, yaml, joblib
from PIL import Image

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", type=Path, required=True)
    ap.add_argument("--probe-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/formal_validation_gate.yaml"))
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    import torch
    from transformers import CLIPModel, CLIPProcessor
    spec = yaml.safe_load(a.config.read_text())["models"]["clip"]
    report = json.loads((a.probe_dir / "artist_probe_report.json").read_text())["results"]["clip"]
    clf = joblib.load(a.probe_dir / report["model_file"]); classes = list(clf.named_steps["classifier"].classes_)
    proc = CLIPProcessor.from_pretrained(spec["id"], revision=spec["revision"])
    model = CLIPModel.from_pretrained(spec["id"], revision=spec["revision"]).eval()
    with open(a.images_dir / "manifest.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    def tv(x): return x if hasattr(x, "shape") else x.pooler_output
    with torch.inference_mode():
        t = tv(model.get_text_features(**proc(text=["Good photo.", "Bad photo.", "A sharp photo.", "A blurry photo."], padding=True, return_tensors="pt"))).float().numpy()
        t = t / np.linalg.norm(t, axis=1, keepdims=True)
        out = []
        for r in rows:
            p = a.images_dir / r["file"]
            if not p.exists(): continue
            with Image.open(p) as im: im = im.convert("RGB")
            v = tv(model.get_image_features(**proc(images=im, return_tensors="pt")))[0].float().numpy(); v = v / np.linalg.norm(v)
            proba = clf.predict_proba(v.reshape(1, -1))[0]
            def iqa(i):
                z = 100.0 * np.array([v @ t[i], v @ t[i + 1]]); z = np.exp(z - z.max()); return float(z[0] / z.sum())
            out.append({**{k: r[k] for k in ("file", "artist_id", "prompt_id", "seed")}, "predicted": classes[int(proba.argmax())],
                        "p_named": float(proba[classes.index(r["artist_id"])]) if r["artist_id"] in classes else float("nan"),
                        "clip_iqa_good": iqa(0), "clip_iqa_sharp": iqa(2)})
    from sklearn.metrics import f1_score
    y, yp = [o["artist_id"] for o in out], [o["predicted"] for o in out]
    per = {c: float(np.mean([a_ == b_ for a_, b_ in zip(y, yp) if a_ == c])) for c in sorted(set(y))}
    res = {"n_images": len(out), "accuracy": float(np.mean([a_ == b_ for a_, b_ in zip(y, yp)])),
           "macro_f1": float(f1_score(y, yp, average="macro", labels=sorted(set(y)))),
           "per_artist_recall": per, "mean_p_named": float(np.nanmean([o["p_named"] for o in out])),
           "mean_clip_iqa_good": float(np.mean([o["clip_iqa_good"] for o in out])),
           "bar": "macro_f1 >= 0.6 (Q2 plan E2)", "meets_bar": None}
    res["meets_bar"] = res["macro_f1"] >= 0.6
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / "e2_probe_validation.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    with open(a.output_dir / "e2_per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(json.dumps({k: v for k, v in res.items() if k != "per_artist_recall"}, indent=1)); print(per)

if __name__ == "__main__":
    main()
