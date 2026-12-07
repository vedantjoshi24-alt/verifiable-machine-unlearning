"""Build an ESD-x or Concept Ablation singleton delta from the merged ORIGINAL SD1.5 LoRA (Q2 plan E3). GPU-only.

The student and a frozen teacher both start from SD1.5 with the ORIGINAL LoRA merged. Only the
attn2.to_k / attn2.to_v weights of the student train. The result is saved as a weight delta on
those projections in the same file layout and report format as build_uce_deltas.py, so
generate_evaluation_scenario.py and the formal gate run unchanged. The file keeps the
uce_<set-hash>.safetensors name the generator looks up; the report's "method" says ESD-x.

Concept Ablation (Kumari et al., 2023, model-based variant): x_t is sampled from the frozen model with the
neutral anchor prompt paired with each edited prompt (for example "a painting by X" -> "a painting"), and the
student's prediction for the edited prompt is regressed onto the frozen prediction for the anchor.

Untested on GPU at the time of writing: run the Van Gogh pilot first and inspect the loss and images.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import yaml

from verifiable_unlearning.data.wikiart_subset import sha256_file
from verifiable_unlearning.domain.versioning import revoked_set_hash
from verifiable_unlearning.unlearning.esd import esd_target
from verifiable_unlearning.unlearning.uce import edit_prompt_pairs

KV = ("attn2.to_k", "attn2.to_v")
XATTN = ("attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--artists-config", type=Path, default=Path("configs/artists.final.yaml"))
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--training-config", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--artist", required=True)
    p.add_argument("--method", choices=["esd-x", "ca"], default="esd-x")
    p.add_argument("--train", choices=["kv", "xattn"], default="kv", help="kv: attn2 key/value (UCE parameters); xattn: all attn2 projections (published ESD-x)")
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--eta", type=float, default=1.0)
    p.add_argument("--ddim-steps", type=int, default=50)
    p.add_argument("--sample-guidance", type=float, default=3.0)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--checkpoint-every", type=int, default=50)
    p.add_argument("--max-minutes", type=float, default=50)
    a = p.parse_args()

    import torch
    from diffusers import DDIMScheduler, UNet2DConditionModel
    from peft import LoraConfig, set_peft_model_state_dict
    from peft.tuners.lora import LoraLayer
    from safetensors.torch import load_file, save_file
    from transformers import CLIPTextModel, CLIPTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("ESD training requires a Colab T4; do not run locally.")
    started = time.monotonic()
    random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    artists = {x["id"]: x["canonical_name"] for x in yaml.safe_load(a.artists_config.read_text())["artists"]}
    if a.artist not in artists:
        raise ValueError(f"Unknown artist {a.artist}")
    train_config = yaml.safe_load(a.training_config.read_text())
    model_id = train_config["model"]["base_model"]
    revision = train_config["model"].get("revision")
    params = {k: getattr(a, k) for k in ("iterations", "learning_rate", "eta", "ddim_steps", "sample_guidance", "resolution", "seed")}
    if a.train != "kv":
        params["train"] = a.train  # kept out of the dict for kv so earlier kv checkpoints still resume
    suffixes = KV if a.train == "kv" else XATTN
    adapter_hash = sha256_file(a.adapter)
    configuration_hash = hashlib.sha256(json.dumps({"method": {"esd-x": "ESD-x", "ca": "CA"}[a.method], "parameters": params, "original_training": train_config}, sort_keys=True).encode()).hexdigest()
    set_hash = revoked_set_hash([a.artist])
    stem = f"uce_{set_hash[:16]}"
    a.output_dir.mkdir(parents=True, exist_ok=True)
    delta_path, report_path = a.output_dir / f"{stem}.safetensors", a.output_dir / f"{stem}.json"
    ckpt_path = a.output_dir / f"{stem}.esd_checkpoint.pt"
    if report_path.is_file():
        print("Delta already complete:", report_path); return
    device = torch.device("cuda")

    def merged_unet():
        unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", revision=revision, torch_dtype=torch.float16).to(device)
        lora = train_config["lora"]
        unet.add_adapter(LoraConfig(r=int(lora["rank"]), lora_alpha=int(lora["alpha"]), target_modules=list(lora["target_modules"])))
        bad = set_peft_model_state_dict(unet, load_file(a.adapter))
        if bad is not None and getattr(bad, "unexpected_keys", []):
            raise ValueError("Unexpected ORIGINAL LoRA keys")
        projections = {}
        for name, module in unet.named_modules():
            if isinstance(module, LoraLayer):
                module.merge(safe_merge=True)
                if name.endswith(suffixes):
                    projections[f"{name}.weight"] = module.base_layer.weight
        return unet, projections

    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer", revision=revision)
    encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", revision=revision, torch_dtype=torch.float16).to(device).eval()
    pairs = dict(edit_prompt_pairs([artists[a.artist]]))  # edited prompt -> neutral anchor
    prompts = tuple(pairs)

    @torch.no_grad()
    def embed(text: str):
        ids = tokenizer(text, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids.to(device)
        return encoder(ids)[0]
    cond = {q: embed(q) for q in set(prompts) | set(pairs.values())}
    uncond = embed("")
    del encoder; torch.cuda.empty_cache()

    teacher, _ = merged_unet(); teacher.eval().requires_grad_(False)
    student, projections = merged_unet()
    student.enable_gradient_checkpointing(); student.train().requires_grad_(False)
    originals = {k: w.detach().float().cpu().clone() for k, w in projections.items()}
    trainable = []
    for w in projections.values():
        w.data = w.data.float(); w.requires_grad_(True); trainable.append(w)
    optim = torch.optim.Adam(trainable, lr=a.learning_rate)
    start, history = 0, []
    if ckpt_path.is_file():
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if state["configuration_sha256"] != configuration_hash or state["adapter_sha256"] != adapter_hash:
            raise ValueError("Checkpoint belongs to another configuration")
        with torch.no_grad():
            for k, w in projections.items():
                w.copy_(originals[k].to(device) + state["deltas"][k].to(device).float())
        optim.load_state_dict(state["optimizer"]); start, history = state["step"], state["history"]
        torch.set_rng_state(state["torch_rng"]); torch.cuda.set_rng_state_all(state["cuda_rng"]); random.setstate(state["py_rng"])
        print(f"Resumed at iteration {start}", flush=True)
    scheduler = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler", revision=revision)
    scheduler.set_timesteps(a.ddim_steps, device=device)
    shape = (1, teacher.config.in_channels, a.resolution // 8, a.resolution // 8)

    def save(step: int, final: bool) -> None:
        deltas = {k: (w.detach().float().cpu() - originals[k]).to(torch.float16).contiguous() for k, w in projections.items()}
        if final:
            tmp = delta_path.with_suffix(".tmp.safetensors"); save_file(deltas, tmp); tmp.replace(delta_path)
            report = {"method": {"esd-x": "ESD-x", "ca": "Concept Ablation"}[a.method], "revoked_artists": [a.artist], "revoked_set_hash": set_hash, "parent": "ORIGINAL",
                      "adapter_sha256": adapter_hash, "configuration_sha256": configuration_hash, "delta_sha256": sha256_file(delta_path),
                      "projection_count": len(deltas), "parameters": params, "trained_parameters": ", ".join(suffixes),
                      "training_prompts": {q: pairs[q] for q in prompts}, "loss_history": history, "train_seconds": time.monotonic() - started,
                      "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
                      "note": "Artifact construction only; forgetting and quality are not verified by this report."}
            report_path.write_text(json.dumps(report, indent=2)); ckpt_path.unlink(missing_ok=True)
        else:
            torch.save({"step": step, "deltas": deltas, "optimizer": optim.state_dict(), "history": history,
                        "configuration_sha256": configuration_hash, "adapter_sha256": adapter_hash,
                        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(), "py_rng": random.getstate()}, ckpt_path)

    for step in range(start, a.iterations):
        prompt = random.choice(prompts); c = cond[prompt]
        sample_c = cond[pairs[prompt]] if a.method == "ca" else c
        stop = random.randrange(a.ddim_steps)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            latents = torch.randn(shape, device=device, dtype=torch.float16) * scheduler.init_noise_sigma
            for t in scheduler.timesteps[:stop]:  # sample x_t from the frozen model, as in ESD
                both = teacher(torch.cat([latents] * 2), t, torch.cat([uncond, sample_c])).sample
                eu, ec = both.chunk(2)
                latents = scheduler.step(eu + a.sample_guidance * (ec - eu), t, latents).prev_sample.to(torch.float16)
            t = scheduler.timesteps[stop]
            if a.method == "ca":
                target = teacher(latents, t, sample_c).sample.float()
            else:
                both = teacher(torch.cat([latents] * 2), t, torch.cat([uncond, c])).sample.float()
                target = esd_target(*both.chunk(2), a.eta)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = student(latents, t, c).sample.float()
        loss = torch.nn.functional.mse_loss(pred, target)
        optim.zero_grad(set_to_none=True); loss.backward(); optim.step()
        history.append({"iteration": step + 1, "loss": float(loss.item()), "timestep": int(t)})
        if (step + 1) % 10 == 0:
            print(f"[{step + 1}/{a.iterations}] loss {loss.item():.5f} t={int(t)} {(time.monotonic() - started) / 60:.1f} min", flush=True)
        if step + 1 == a.iterations:
            save(step + 1, final=True); print("Saved", delta_path, flush=True); return
        if (step + 1) % a.checkpoint_every == 0 or time.monotonic() - started > (a.max_minutes - 2) * 60:
            save(step + 1, final=False)
            if time.monotonic() - started > (a.max_minutes - 2) * 60:
                print("Session budget reached; rerun to resume.", flush=True); return


if __name__ == "__main__":
    main()
