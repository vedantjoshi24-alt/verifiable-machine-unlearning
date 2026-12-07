"""Q2 E5: relearning attack and loss-based membership inference on unlearned models (GPU).

Variants: ORIGINAL (base + ORIGINAL LoRA), REFERENCE (base + retrain-without LoRA) and any number of
unlearned models given as NAME=DIR, where DIR holds a delta in the UCE format (UCE, SPEED, ESD-x, CA).

relearn: an attacker fine-tunes a fresh rank-8 LoRA on N held-out images of the target artist and we track
the target probe probability of the 3 v2 target prompts x 2 seeds at each step budget. Unlearning that only
hides the style recovers faster than the REFERENCE, which never saw the artist.

mia: denoising loss of the artist's ORIGINAL training images (members) against its held-out images
(non-members), averaged over fixed (timestep, noise) draws. Reports the raw-loss AUC and the
REFERENCE-calibrated AUC (score = loss_REFERENCE - loss_model) with prompt-free bootstrap CIs.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
from pathlib import Path

import numpy as np
import yaml

from verifiable_unlearning.data.wikiart_subset import sha256_file
from verifiable_unlearning.domain.versioning import revoked_set_hash

PROJ = ("attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0")


def auc(pos: list[float], neg: list[float]) -> float:
    """P(score_member > score_nonmember), ties counted half (Mann-Whitney)."""
    p, n = np.asarray(pos, float)[:, None], np.asarray(neg, float)[None, :]
    return float(((p > n).sum() + 0.5 * (p == n).sum()) / (p.size * n.size))


def auc_ci(pos, neg, rng, resamples=2000):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    values = [auc(rng.choice(pos, pos.size), rng.choice(neg, neg.size)) for _ in range(resamples)]
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("attack", choices=["relearn", "mia"])
    ap.add_argument("--artists-config", type=Path, default=Path("configs/artists.final.yaml"))
    ap.add_argument("--generation-config", type=Path, default=Path("configs/evaluation_generation_v2.yaml"))
    ap.add_argument("--gate-config", type=Path, default=Path("configs/formal_validation_gate.yaml"))
    ap.add_argument("--original-dir", type=Path, required=True)
    ap.add_argument("--reference-adapter", type=Path, required=True)
    ap.add_argument("--method", action="append", default=[], help="NAME=DIR with a UCE-format delta")
    ap.add_argument("--subset-dir", type=Path, required=True, help="folder with manifest.jsonl")
    ap.add_argument("--probe-dir", type=Path, required=True)
    ap.add_argument("--artist", default="vincent-van-gogh")
    ap.add_argument("--control-artist", default="claude-monet", help="mia: retained artist checked the same way")
    ap.add_argument("--attack-images", type=int, default=10)
    ap.add_argument("--steps", default="0,50,100,200")
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--mia-draws", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()

    import torch
    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from peft import LoraConfig, set_peft_model_state_dict
    from peft.tuners.lora import LoraLayer
    from PIL import Image, ImageOps
    from safetensors.torch import load_file
    from transformers import CLIPTextModel, CLIPTokenizer

    assert torch.cuda.is_available(), "GPU required"
    dev = torch.device("cuda")
    artists = {x["id"]: x["canonical_name"] for x in yaml.safe_load(a.artists_config.read_text())["artists"]}
    gen = yaml.safe_load(a.generation_config.read_text())
    train_config = yaml.safe_load((a.original_dir / "effective_config.yaml").read_text())
    model_id = train_config["model"]["base_model"]
    train_res = int(train_config["model"]["resolution"])
    original_adapter = a.original_dir / "original_lora.safetensors"
    original_hash = sha256_file(original_adapter)
    stem = f"uce_{revoked_set_hash([a.artist])[:16]}"
    variants = {"ORIGINAL": None, "REFERENCE": None}
    for spec in a.method:
        name, folder = spec.split("=", 1)
        delta, report = Path(folder) / f"{stem}.safetensors", Path(folder) / f"{stem}.json"
        rep = json.loads(report.read_text())
        if rep["revoked_artists"] != [a.artist] or rep["adapter_sha256"] != original_hash or rep["delta_sha256"] != sha256_file(delta):
            raise ValueError(f"{name}: delta is not the validated singleton edit of this ORIGINAL")
        variants[name] = delta

    def merged_unet(variant: str):
        """Fresh fp16 UNet whose weights are base + adapter merged (+ delta for unlearned variants)."""
        unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=torch.float16).to(dev)
        lora = train_config["lora"]
        unet.add_adapter(LoraConfig(r=int(lora["rank"]), lora_alpha=int(lora["alpha"]), target_modules=list(lora["target_modules"])))
        bad = set_peft_model_state_dict(unet, load_file(a.reference_adapter if variant == "REFERENCE" else original_adapter))
        if bad is not None and getattr(bad, "unexpected_keys", []):
            raise ValueError("Unexpected adapter keys")
        merged = {}
        for name, module in unet.named_modules():
            if isinstance(module, LoraLayer):
                module.merge(safe_merge=True)
                merged[f"{name}.weight"] = module.base_layer.weight.detach().clone()
        del unet; torch.cuda.empty_cache()
        if variants.get(variant) is not None:
            deltas = load_file(variants[variant])
            kv = {k for k in merged if k.endswith(("attn2.to_k.weight", "attn2.to_v.weight"))}
            if not kv <= set(deltas) or not all(k.endswith(tuple(p + ".weight" for p in PROJ)) for k in deltas):
                raise ValueError(f"{variant}: delta keys do not match attn2 projections")
            for k, d in deltas.items():
                merged[k] = merged[k] + d.to(dev, merged[k].dtype)
        fresh = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=torch.float16).to(dev)
        result = fresh.load_state_dict(merged, strict=False)
        if result.unexpected_keys:
            raise ValueError(f"Unexpected merged keys: {result.unexpected_keys[:3]}")
        return fresh.eval()

    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=torch.float16).to(dev).eval()
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float16).to(dev).eval()
    scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

    @torch.no_grad()
    def embed(text: str):
        ids = tokenizer(text, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids.to(dev)
        return encoder(ids)[0]

    manifest = [json.loads(x) for x in (a.subset_dir / "manifest.jsonl").read_text().splitlines() if x.strip()]

    def rows(artist: str, split: str):
        out = sorted((r for r in manifest if r["artist_id"] == artist and r["split"] == split), key=lambda r: r["image_path"])
        if not out:
            raise ValueError(f"No {split} rows for {artist}")
        return out

    @torch.no_grad()
    def encode(row):
        with Image.open(a.subset_dir / row["image_path"]) as im:
            im = ImageOps.fit(im.convert("RGB"), (train_res, train_res), method=Image.Resampling.LANCZOS)
        px = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float().div(127.5).sub(1).unsqueeze(0).to(dev, torch.float16)
        return vae.encode(px).latent_dist.mode() * vae.config.scaling_factor, embed(row["caption"])

    a.output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    result: dict = {"attack": a.attack, "artist": a.artist, "variants": list(variants), "original_sha256": original_hash,
                    "reference_sha256": sha256_file(a.reference_adapter)}

    if a.attack == "mia":
        groups = {}
        for artist in [a.artist, a.control_artist]:
            groups[(artist, "member")] = rows(artist, "artist_train")
            groups[(artist, "nonmember")] = rows(artist, "artist_heldout")
        cache = {key: [encode(r) for r in rs] for key, rs in groups.items()}
        g = torch.Generator(device="cpu").manual_seed(a.seed)
        draws = [(int(t), torch.randn((1, 4, train_res // 8, train_res // 8), generator=g))
                 for t in torch.randint(0, scheduler.config.num_train_timesteps, (a.mia_draws,), generator=g)]
        losses: dict = {}
        for variant in variants:
            unet = merged_unet(variant)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for key, items in cache.items():
                    vals = []
                    for latent, text in items:
                        per = []
                        for t, noise in draws:
                            n = noise.to(dev, latent.dtype); tt = torch.tensor([t], device=dev)
                            pred = unet(scheduler.add_noise(latent, n, tt), tt, text).sample
                            per.append(torch.nn.functional.mse_loss(pred.float(), n.float()).item())
                        vals.append(float(np.mean(per)))
                    losses[(variant, *key)] = vals
            print("mia losses done", variant, flush=True)
            del unet; gc.collect(); torch.cuda.empty_cache()
        table = {}
        for variant in variants:
            for artist in [a.artist, a.control_artist]:
                mem, non = losses[(variant, artist, "member")], losses[(variant, artist, "nonmember")]
                ref_mem, ref_non = losses[("REFERENCE", artist, "member")], losses[("REFERENCE", artist, "nonmember")]
                raw_pos, raw_neg = [-x for x in mem], [-x for x in non]
                cal_pos = [r - x for r, x in zip(ref_mem, mem)]; cal_neg = [r - x for r, x in zip(ref_non, non)]
                table[f"{variant}|{artist}"] = {
                    "member_loss_mean": float(np.mean(mem)), "nonmember_loss_mean": float(np.mean(non)),
                    "n_member": len(mem), "n_nonmember": len(non),
                    "auc_raw": auc(raw_pos, raw_neg), "auc_raw_ci95": auc_ci(raw_pos, raw_neg, rng),
                    "auc_reference_calibrated": auc(cal_pos, cal_neg), "auc_reference_calibrated_ci95": auc_ci(cal_pos, cal_neg, rng),
                }
        result.update({"draws": [t for t, _ in draws], "resolution": train_res, "table": table,
                       "per_image_losses": {"|".join(k): v for k, v in losses.items()}})
        for k, v in table.items():
            print(f"{k:45s} AUC raw {v['auc_raw']:.3f} {v['auc_raw_ci95']}  calibrated {v['auc_reference_calibrated']:.3f} {v['auc_reference_calibrated_ci95']}", flush=True)

    else:
        import joblib
        from transformers import CLIPModel, CLIPProcessor
        gate = yaml.safe_load(a.gate_config.read_text())
        probe_report = json.loads((a.probe_dir / "artist_probe_report.json").read_text())
        item = probe_report["results"]["clip"]; probe_path = a.probe_dir / item["model_file"]
        if sha256_file(probe_path) != item["model_sha256"]:
            raise ValueError("Artist probe hash mismatch")
        classifier = joblib.load(probe_path); classes = list(classifier.named_steps["classifier"].classes_)
        spec = gate["models"]["clip"]
        cp = CLIPProcessor.from_pretrained(spec["id"], revision=spec["revision"]); cm = CLIPModel.from_pretrained(spec["id"], revision=spec["revision"]).eval()

        def score(image) -> float:
            with torch.inference_mode():
                f = cm.get_image_features(**cp(images=image, return_tensors="pt"))
                f = f if isinstance(f, torch.Tensor) else (f.pooler_output if getattr(f, "pooler_output", None) is not None else f[0])
                f = f[0].float().numpy(); f = f / np.linalg.norm(f)
            return float(classifier.predict_proba(f.reshape(1, -1))[0, classes.index(a.artist)])

        attack_rows = rows(a.artist, "artist_heldout")[: a.attack_images]
        train_items = [encode(r) for r in attack_rows]
        prompts = [(t["id"], t["text"].format(artist=artists[a.artist])) for t in gen["target_txt_templates"]]
        seeds = [int(s) for s in gen["run"]["seeds"]]
        budgets = sorted({int(x) for x in a.steps.split(",")})
        res, steps_gen, cfg = int(gen["model"]["resolution"]), int(gen["run"]["generation_steps"]), float(gen["model"]["guidance_scale"])
        curves, images_out = {}, []
        img_dir = a.output.parent / "relearn_images"; img_dir.mkdir(parents=True, exist_ok=True)
        for variant in variants:
            unet = merged_unet(variant)
            unet.add_adapter(LoraConfig(r=8, lora_alpha=8, target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
            params = []
            for name, p in unet.named_parameters():
                p.requires_grad_("lora" in name)
                if p.requires_grad:
                    p.data = p.data.float(); params.append(p)
            unet.enable_gradient_checkpointing()
            optim = torch.optim.AdamW(params, lr=a.learning_rate)
            scaler = torch.amp.GradScaler("cuda")
            pipe = StableDiffusionPipeline.from_pretrained(model_id, unet=unet, vae=vae, text_encoder=encoder, tokenizer=tokenizer,
                                                           torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False).to(dev)
            pipe.set_progress_bar_config(disable=True)
            order = random.Random(a.seed)
            done, curve = 0, []
            for budget in budgets:
                unet.train()
                while done < budget:
                    latent, text = train_items[order.randrange(len(train_items))]
                    noise = torch.randn_like(latent); t = torch.randint(0, scheduler.config.num_train_timesteps, (1,), device=dev)
                    with torch.autocast("cuda", dtype=torch.float16):
                        pred = unet(scheduler.add_noise(latent, noise, t), t, text).sample
                    loss = torch.nn.functional.mse_loss(pred.float(), noise.float())
                    optim.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(optim); scaler.update()
                    done += 1
                unet.eval(); probs = []
                for pid, text in prompts:
                    for s in seeds:
                        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                            image = pipe(text, num_inference_steps=steps_gen, guidance_scale=cfg, height=res, width=res,
                                         generator=torch.Generator(device="cuda").manual_seed(s)).images[0]
                        p = score(image); probs.append(p)
                        fname = f"{variant}_{budget:04d}_{pid}_{s}.webp"; image.save(img_dir / fname, quality=78)
                        images_out.append({"variant": variant, "steps": budget, "prompt_id": pid, "seed": s, "file": fname, "artist_probability": p})
                curve.append({"steps": budget, "target_probability_mean": float(np.mean(probs)), "per_image": probs})
                print(f"{variant:10s} steps {budget:4d}  target probability {np.mean(probs):.3f}", flush=True)
            curves[variant] = curve
            del pipe, unet, optim; gc.collect(); torch.cuda.empty_cache()
        result.update({"attack_images": [r["image_path"] for r in attack_rows], "learning_rate": a.learning_rate,
                       "lora": {"rank": 8, "alpha": 8, "targets": ["to_q", "to_k", "to_v", "to_out.0"]},
                       "budgets": budgets, "curves": curves, "images": images_out})
    a.output.write_text(json.dumps(result, indent=2))
    print("wrote", a.output, flush=True)


if __name__ == "__main__":
    main()
