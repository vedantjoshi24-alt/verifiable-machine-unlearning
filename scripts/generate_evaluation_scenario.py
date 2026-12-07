"""Generate one resumable 40/52-image formal evaluation scenario on a T4."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import yaml

from verifiable_unlearning.data.wikiart_subset import sha256_file
from verifiable_unlearning.domain.versioning import revoked_set_hash
from verifiable_unlearning.evaluation.generation_plan import scenario_tasks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/evaluation_generation.yaml"))
    parser.add_argument("--artists-config", type=Path, default=Path("configs/artists.final.yaml"))
    parser.add_argument("--target-artist", required=True)
    parser.add_argument("--original-dir", type=Path, required=True)
    parser.add_argument("--references-dir", type=Path, required=True)
    parser.add_argument("--uce-dir", type=Path, required=True)
    parser.add_argument("--content-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--benchmark-report", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    import torch
    from diffusers import AutoPipelineForImage2Image, StableDiffusionPipeline, UNet2DConditionModel
    from peft import LoraConfig, set_peft_model_state_dict
    from peft.tuners.lora import LoraLayer
    from PIL import Image, ImageDraw, ImageOps
    from safetensors.torch import load_file

    if not torch.cuda.is_available():
        raise SystemExit("Formal generation requires a Colab T4; do not run locally.")
    config: dict[str, Any] = yaml.safe_load(args.config.read_text())
    artists_config: dict[str, Any] = yaml.safe_load(args.artists_config.read_text())
    artists = {entry["id"]: entry["canonical_name"] for entry in artists_config["artists"]}
    if args.target_artist not in artists:
        raise ValueError(f"Unknown target artist: {args.target_artist}")
    full_artists = list(artists_config["full_verification_artists"])
    tasks = scenario_tasks(
        target_id=args.target_artist, artist_names=artists, full_artists=full_artists,
        seeds=config["run"]["seeds"], target_templates=config["target_txt_templates"],
        content_images=config["content_images"], retention_template=config["retention_template"],
        retained_ids=config["retained_artists"][args.target_artist],
        retention_seeds=config["run"].get("retention_seeds"),
        pilot=bool(config["run"].get("pilot", False)),
    )
    plan_hash = hashlib.sha256(json.dumps(tasks, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    original_adapter = args.original_dir / "original_lora.safetensors"
    train_config_path = args.original_dir / "effective_config.yaml"
    train_config = yaml.safe_load(train_config_path.read_text())
    if train_config["model"]["base_model"] != config["model"]["base_model"]:
        raise ValueError("Generation base model differs from ORIGINAL training")
    original_hash = sha256_file(original_adapter)
    delta_path = args.uce_dir / f"uce_{revoked_set_hash([args.target_artist])[:16]}.safetensors"
    delta_report_path = delta_path.with_suffix(".json")
    delta_report = json.loads(delta_report_path.read_text())
    if (delta_report["revoked_artists"] != [args.target_artist]
        or delta_report["adapter_sha256"] != original_hash
        or delta_report["delta_sha256"] != sha256_file(delta_path)):
        raise ValueError("UCE delta is not the validated singleton edit of this ORIGINAL")
    is_full = args.target_artist in full_artists
    reference_adapter = args.references_dir / args.target_artist / f"reference_{args.target_artist}_lora.safetensors"
    if is_full and not reference_adapter.is_file():
        raise FileNotFoundError(reference_adapter)
    reference_hash = sha256_file(reference_adapter) if is_full else None
    resolution = int(config["model"]["resolution"])
    contents: dict[str, Image.Image] = {}
    content_evidence: dict[str, dict[str, str]] = {}
    for item in config["content_images"]:
        path = args.content_dir / item["file"]
        if sha256_file(path) != item["sha256"]:
            raise ValueError(f"Content source hash mismatch: {item['id']}")
        with Image.open(path) as image:
            processed = ImageOps.pad(image.convert("RGB"), (resolution, resolution), method=Image.Resampling.LANCZOS, color=(127, 127, 127))
        contents[item["id"]] = processed
        content_evidence[item["id"]] = {
            "source_sha256": item["sha256"], "source": item["source"],
            "processed_pixels_sha256": hashlib.sha256(processed.tobytes()).hexdigest(),
        }
    identity = hashlib.sha256(json.dumps({
        "config": config, "artists": artists_config, "plan_sha256": plan_hash,
        "original_sha256": original_hash, "reference_sha256": reference_hash,
        "delta_sha256": delta_report["delta_sha256"], "contents": content_evidence,
    }, sort_keys=True).encode()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()

    def load_variant(variant: str):
        adapter = reference_adapter if variant == "REFERENCE" else original_adapter
        unet = UNet2DConditionModel.from_pretrained(config["model"]["base_model"], subfolder="unet", torch_dtype=torch.float16).to("cuda").eval()
        lora = train_config["lora"]
        unet.add_adapter(LoraConfig(r=int(lora["rank"]), lora_alpha=int(lora["alpha"]), target_modules=list(lora["target_modules"])))
        incompatible = set_peft_model_state_dict(unet, load_file(adapter))
        if incompatible is not None and getattr(incompatible, "unexpected_keys", []):
            raise ValueError(f"Unexpected {variant} adapter keys")
        projections = {}
        for layer_name, module in unet.named_modules():
            if isinstance(module, LoraLayer):
                module.merge(safe_merge=True)
                if layer_name.endswith(("attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0")):
                    projections[f"{layer_name}.weight"] = module.base_layer.weight
        if variant == "UNLEARNED":
            deltas = load_file(delta_path)
            # Every delta covers attn2 key/value (UCE, SPEED); ESD-x may also cover query/output.
            kv = {k for k in projections if k.endswith(("attn2.to_k.weight", "attn2.to_v.weight"))}
            if not kv <= set(deltas) or not set(deltas) <= set(projections):
                raise ValueError("UCE delta keys do not match merged ORIGINAL projections")
            with torch.no_grad():
                for key, weight in projections.items():
                    if key not in deltas:
                        continue
                    if tuple(deltas[key].shape) != tuple(weight.shape):
                        raise ValueError(f"UCE delta shape mismatch: {key}")
                    weight.add_(deltas[key].to(weight.device, weight.dtype))
        pipe = StableDiffusionPipeline.from_pretrained(
            config["model"]["base_model"], unet=unet, torch_dtype=torch.float16,
            safety_checker=None, requires_safety_checker=False,
        ).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        img_pipe = AutoPipelineForImage2Image.from_pipe(pipe)
        img_pipe.set_progress_bar_config(disable=True)
        return pipe, img_pipe

    def generate(pipe, img_pipe, task: dict[str, object], steps: int) -> Image.Image:
        generator = torch.Generator(device="cuda").manual_seed(int(task["seed"]))
        kwargs = {
            "prompt": str(task["prompt"]), "num_inference_steps": steps,
            "guidance_scale": float(config["model"]["guidance_scale"]), "generator": generator,
        }
        with torch.inference_mode():
            if task["mode"] == "txt2img":
                return pipe(**kwargs, height=resolution, width=resolution).images[0]
            return img_pipe(
                **kwargs, image=contents[str(task["content_id"])],
                strength=float(config["model"]["img2img_strength"]),
            ).images[0]

    if args.benchmark_only:
        pipe, img_pipe = load_variant("ORIGINAL")
        representatives = [
            next(task for task in tasks if task["mode"] == "txt2img" and task["variant"] == "ORIGINAL"),
            next(task for task in tasks if task["mode"] == "img2img" and task["variant"] == "ORIGINAL"),
        ]
        timings = []
        steps = int(config["run"]["benchmark_steps"])
        for task in representatives:
            started = time.monotonic(); generate(pipe, img_pipe, task, steps)
            elapsed = time.monotonic() - started; timings.append({"mode": task["mode"], "seconds": elapsed})
            print(f"{task['mode']}: {elapsed:.2f}s", flush=True)
        seconds_per_step = max(item["seconds"] for item in timings) / steps
        estimated_per_image = seconds_per_step * int(config["run"]["generation_steps"]) * 1.5
        max_tasks = max(1, math.floor(40 * 60 / estimated_per_image))
        report = {
            "target_artist": args.target_artist, "plan_sha256": plan_hash,
            "task_count": len(tasks), "benchmark_steps": steps, "timings": timings,
            "generation_steps": int(config["run"]["generation_steps"]),
            "recommended_max_tasks_per_session": max_tasks,
            "estimated_scenario_minutes": len(tasks) * estimated_per_image / 60,
            "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "note": "Two-image throughput benchmark; no evaluation output saved.",
        }
        target = args.benchmark_report or (args.output_dir / "benchmark.json")
        target.parent.mkdir(parents=True, exist_ok=True); target.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return

    if not args.benchmark_report or not args.benchmark_report.is_file():
        raise FileNotFoundError("Run and pass the scenario benchmark first")
    benchmark = json.loads(args.benchmark_report.read_text())
    if benchmark["target_artist"] != args.target_artist or benchmark["plan_sha256"] != plan_hash:
        raise ValueError("Benchmark belongs to another scenario plan")
    steps = int(config["run"]["generation_steps"])
    max_tasks_this_session = int(benchmark["recommended_max_tasks_per_session"])
    progress_path = args.output_dir / "progress.json"
    if progress_path.is_file():
        if not args.resume:
            raise FileExistsError("Progress exists; rerun with --resume")
        progress = json.loads(progress_path.read_text())
        if progress["identity_sha256"] != identity:
            raise ValueError("Resume state belongs to another scenario identity")
    else:
        existing = list(args.output_dir.glob("*.webp"))
        if existing:
            raise ValueError("Images exist without validated progress state")
        progress = {"identity_sha256": identity, "completed": {}}
        progress_path.write_text(json.dumps(progress, indent=2))
    planned_ids = {str(task["task_id"]) for task in tasks}
    if set(progress["completed"]) - planned_ids:
        raise ValueError("Progress contains tasks outside this scenario plan")
    for task_id, item in progress["completed"].items():
        output_path = args.output_dir / item["file"]
        if not output_path.is_file() or sha256_file(output_path) != item["sha256"]:
            raise ValueError(f"Completed output is missing or corrupted: {task_id}")
    processed_this_session = 0
    for variant in ("ORIGINAL", "UNLEARNED", "REFERENCE"):
        variant_tasks = [task for task in tasks if task["variant"] == variant]
        pending = [task for task in variant_tasks if task["task_id"] not in progress["completed"]]
        if not pending:
            continue
        pipe, img_pipe = load_variant(variant)
        for task in pending:
            if processed_this_session >= max_tasks_this_session:
                print("Benchmark task cap reached. Resume in a fresh T4 runtime.", flush=True)
                return
            image_started = time.monotonic()
            image = generate(pipe, img_pipe, task, steps)
            output_path = args.output_dir / f"{task['task_id']}.webp"
            if output_path.exists():
                raise FileExistsError(f"Untracked output exists: {output_path}")
            image.save(output_path, format="WEBP", quality=int(config["output"]["webp_quality"]), method=6)
            evidence = {**task, "file": output_path.name, "sha256": sha256_file(output_path), "seconds": time.monotonic() - image_started}
            progress["completed"][str(task["task_id"])] = evidence
            temporary = progress_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(progress, indent=2)); temporary.replace(progress_path)
            processed_this_session += 1
            print(f"{len(progress['completed'])}/{len(tasks)} {variant} {task['mode']} {task['task_id']}", flush=True)
            if time.monotonic() - run_started >= (int(config["run"]["max_minutes"]) - 2) * 60:
                print("Session time budget reached. Resume in a fresh T4 runtime.", flush=True)
                return
        del img_pipe, pipe
        gc.collect(); torch.cuda.empty_cache()
    if len(progress["completed"]) != len(tasks):
        raise RuntimeError("Scenario ended without all planned tasks")
    ordered_outputs = [progress["completed"][str(task["task_id"])] for task in tasks]
    manifest = {
        "status": "generation_complete_metrics_pending",
        "target_artist": args.target_artist, "verification_level": "FULL" if is_full else "PARTIAL",
        "identity_sha256": identity, "plan_sha256": plan_hash, "task_count": len(tasks),
        "generation_steps": steps, "img2img_strength": config["model"]["img2img_strength"],
        "resolution": resolution, "original_adapter_sha256": original_hash,
        "reference_adapter_sha256": reference_hash, "uce_delta_sha256": delta_report["delta_sha256"],
        "content_evidence": content_evidence, "outputs": ordered_outputs,
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "note": "Generated corpus only. No forgetting, retention, or quality result until metric and human review stages.",
    }
    manifest_path = args.output_dir / "scenario_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    # Compact preview: first target txt2img and astronaut img2img for each available variant.
    variants = ["ORIGINAL", "UNLEARNED"] + (["REFERENCE"] if is_full else [])
    preview = Image.new("RGB", (resolution * len(variants), resolution * 2 + 36), "white")
    draw = ImageDraw.Draw(preview)
    for column, variant in enumerate(variants):
        draw.text((column * resolution + 10, 10), variant, fill="black")
        chosen = [
            next(item for item in ordered_outputs if item["variant"] == variant and item["role"] == "target" and item["mode"] == "txt2img"),
            next(item for item in ordered_outputs if item["variant"] == variant and item["content_id"] == "astronaut"),
        ]
        for row, item in enumerate(chosen):
            with Image.open(args.output_dir / item["file"]) as image:
                preview.paste(image.convert("RGB"), (column * resolution, 36 + row * resolution))
    preview_path = args.output_dir / "scenario_preview.webp"
    preview.save(preview_path, format="WEBP", quality=75, method=6)
    print(f"Scenario complete: {manifest_path}")


if __name__ == "__main__":
    main()
