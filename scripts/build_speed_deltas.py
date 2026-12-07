"""Build a SPEED singleton delta from the merged ORIGINAL SD1.5 LoRA (Q2 plan E3).

Closed form, so it also runs on CPU (slow to load, seconds to solve). Edits attn2.to_v only, as in
SPEED; attn2.to_k gets an all-zero delta so the file matches the UCE delta layout that
generate_evaluation_scenario.py applies. Target/anchor pairs and the retain set (the other nine
artists) are the same prompt constructions UCE uses. Invariants: the [SOT] embedding and the
null-text embedding.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import yaml

from verifiable_unlearning.data.wikiart_subset import sha256_file
from verifiable_unlearning.domain.versioning import revoked_set_hash
from verifiable_unlearning.unlearning.speed import speed_weight_delta
from verifiable_unlearning.unlearning.uce import edit_prompt_pairs, preservation_prompts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--artists-config", type=Path, default=Path("configs/artists.final.yaml"))
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--training-config", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--artist", required=True)
    p.add_argument("--threshold", type=float, default=1e-1)
    p.add_argument("--augment", type=int, default=10)
    p.add_argument("--rank", type=int, default=1)
    p.add_argument("--seed", type=int, default=20261207)
    a = p.parse_args()

    import torch
    from diffusers import UNet2DConditionModel
    from peft import LoraConfig, set_peft_model_state_dict
    from peft.tuners.lora import LoraLayer
    from safetensors.torch import load_file, save_file
    from transformers import CLIPTextModel, CLIPTokenizer

    started = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    artists = {x["id"]: x["canonical_name"] for x in yaml.safe_load(a.artists_config.read_text())["artists"]}
    if a.artist not in artists:
        raise ValueError(f"Unknown artist {a.artist}")
    train_config = yaml.safe_load(a.training_config.read_text())
    model_id, revision = train_config["model"]["base_model"], train_config["model"].get("revision")
    params = {k: getattr(a, k) for k in ("threshold", "augment", "rank", "seed")}
    adapter_hash = sha256_file(a.adapter)
    configuration_hash = hashlib.sha256(json.dumps({"method": "SPEED", "parameters": params, "original_training": train_config}, sort_keys=True).encode()).hexdigest()
    set_hash = revoked_set_hash([a.artist]); stem = f"uce_{set_hash[:16]}"
    a.output_dir.mkdir(parents=True, exist_ok=True)
    delta_path, report_path = a.output_dir / f"{stem}.safetensors", a.output_dir / f"{stem}.json"
    if report_path.is_file():
        print("Delta already complete:", report_path); return

    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", revision=revision, torch_dtype=dtype).to(device).eval()
    lora = train_config["lora"]
    unet.add_adapter(LoraConfig(r=int(lora["rank"]), lora_alpha=int(lora["alpha"]), target_modules=list(lora["target_modules"])))
    bad = set_peft_model_state_dict(unet, load_file(a.adapter))
    if bad is not None and getattr(bad, "unexpected_keys", []):
        raise ValueError("Unexpected ORIGINAL LoRA keys")
    weights = {}
    for name, module in unet.named_modules():
        if isinstance(module, LoraLayer) and name.endswith(("attn2.to_k", "attn2.to_v")):
            module.merge(safe_merge=True)
            weights[f"{name}.weight"] = module.base_layer.weight.detach().double().cpu()
    del unet
    if not weights or len(weights) % 2:
        raise RuntimeError("Could not identify the cross-attention key/value projections")

    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer", revision=revision)
    encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", revision=revision, torch_dtype=dtype).to(device).eval()

    @torch.no_grad()
    def hidden(text: str):
        tok = tokenizer(text, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
        return encoder(tok.input_ids.to(device))[0][0].double().cpu(), int(tok.attention_mask.sum().item())

    def last_token(text: str):  # same convention as build_uce_deltas: token before end-of-text
        h, n = hidden(text); return h[max(0, n - 2)]

    pairs = edit_prompt_pairs([artists[a.artist]])
    edit = torch.stack([last_token(e) for e, _ in pairs]); guide = torch.stack([last_token(g) for _, g in pairs])
    retain_prompts = preservation_prompts(artists[x] for x in artists if x != a.artist)
    retain = torch.stack([last_token(q) for q in retain_prompts])
    null_hidden, _ = hidden("")
    invariants = torch.stack([null_hidden[0], null_hidden[1]])  # [SOT] and the null-text end token
    del encoder

    deltas, infos = {}, {}
    for key, w in weights.items():
        if key.endswith("to_v.weight"):
            d, info = speed_weight_delta(w, edit, guide, retain, invariants, threshold=a.threshold, augment=a.augment, rank=a.rank, seed=a.seed)
            infos[key] = info
        else:
            d = torch.zeros_like(w)
        deltas[key] = d.to(torch.float16).contiguous()
    tmp = delta_path.with_suffix(".tmp.safetensors"); save_file(deltas, tmp); tmp.replace(delta_path)
    report = {"method": "SPEED", "revoked_artists": [a.artist], "revoked_set_hash": set_hash, "parent": "ORIGINAL",
              "adapter_sha256": adapter_hash, "configuration_sha256": configuration_hash, "delta_sha256": sha256_file(delta_path),
              "projection_count": len(deltas), "edited_projections": "attn2.to_v (attn2.to_k delta is zero)", "parameters": params,
              "edit_prompt_count": len(pairs), "retain_prompt_count": len(retain_prompts),
              "null_space_dims": sorted({v["null_space_dim"] for v in infos.values()}),
              "retain_refined_counts": sorted({v["retain_refined"] for v in infos.values()}),
              "solve_seconds": time.monotonic() - started, "device": device.type,
              "note": "Artifact construction only; forgetting and quality are not verified by this report."}
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("null_space_dims", "retain_refined_counts", "solve_seconds")}), flush=True)


if __name__ == "__main__":
    main()
