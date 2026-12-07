"""E2 (Q2 plan): generate ORIGINAL-model images with the artist named in the prompt.

10 prompts x 3 seeds x 10 artists = 300 images, to validate the artist probe on
GENERATED images (the probe was only ever validated on real paintings).
GPU (Colab T4). Resumable: existing files are skipped; the manifest is rewritten each image.
"""
from __future__ import annotations
import argparse, csv, hashlib, time
from pathlib import Path
import yaml

PROMPTS = [
    ("riverside-town", "a riverside town under evening light, in the style of {artist}"),
    ("seated-musician", "a seated musician, in the style of {artist}"),
    ("still-life", "flowers and fruit arranged as a still life, in the style of {artist}"),
    ("harbour", "boats in a harbour at dawn, in the style of {artist}"),
    ("portrait", "a portrait of a woman in a blue dress, in the style of {artist}"),
    ("village-street", "a narrow village street after rain, in the style of {artist}"),
    ("forest-path", "a path through a forest in autumn, in the style of {artist}"),
    ("night-sky", "a night sky over a quiet town, in the style of {artist}"),
    ("market", "a busy market square with many figures, in the style of {artist}"),
    ("mountain-lake", "a mountain lake with a small cabin, in the style of {artist}"),
]
SEEDS = [20261101, 20261102, 20261103]

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--original-dir", type=Path, required=True)
    ap.add_argument("--artists-config", type=Path, default=Path("configs/artists.final.yaml"))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=22)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--max-minutes", type=float, default=150.0)
    a = ap.parse_args()
    import torch
    from diffusers import StableDiffusionPipeline, UNet2DConditionModel
    from peft import LoraConfig, set_peft_model_state_dict
    from peft.tuners.lora import LoraLayer
    from safetensors.torch import load_file
    if not torch.cuda.is_available():
        raise SystemExit("Needs a GPU runtime.")
    artists = {e["id"]: e["canonical_name"] for e in yaml.safe_load(a.artists_config.read_text())["artists"]}
    cfg = yaml.safe_load((a.original_dir / "effective_config.yaml").read_text())
    base, rev = cfg["model"]["base_model"], cfg["model"].get("revision")
    kw = {"revision": rev} if rev else {}
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", torch_dtype=torch.float16, **kw).to("cuda").eval()
    lora = cfg["lora"]
    unet.add_adapter(LoraConfig(r=int(lora["rank"]), lora_alpha=int(lora["alpha"]), target_modules=list(lora["target_modules"])))
    inc = set_peft_model_state_dict(unet, load_file(a.original_dir / "original_lora.safetensors"))
    if inc is not None and getattr(inc, "unexpected_keys", []):
        raise ValueError("Unexpected adapter keys")
    for _, m in unet.named_modules():
        if isinstance(m, LoraLayer):
            m.merge(safe_merge=True)
    pipe = StableDiffusionPipeline.from_pretrained(base, unet=unet, torch_dtype=torch.float16, safety_checker=None,
                                                   requires_safety_checker=False, **kw).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.monotonic()
    for artist_id, name in artists.items():
        for pid, tmpl in PROMPTS:
            for seed in SEEDS:
                fname = f"{artist_id}__{pid}__{seed}.webp"
                path = a.output_dir / fname
                prompt = tmpl.format(artist=name)
                if not path.exists():
                    if (time.monotonic() - t0) / 60 > a.max_minutes:
                        print("time budget reached; rerun to resume"); break
                    g = torch.Generator(device="cuda").manual_seed(seed)
                    img = pipe(prompt=prompt, num_inference_steps=a.steps, guidance_scale=a.guidance, generator=g).images[0]
                    img.save(path, "WEBP", quality=90)
                rows.append({"file": fname, "artist_id": artist_id, "prompt_id": pid, "seed": seed, "prompt": prompt,
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""})
        with open(a.output_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["file", "artist_id", "prompt_id", "seed", "prompt", "sha256"]); w.writeheader(); w.writerows(rows)
    print(f"generated/kept {sum(1 for r in rows if r['sha256'])} of {len(artists)*len(PROMPTS)*len(SEEDS)} images")

if __name__ == "__main__":
    main()
