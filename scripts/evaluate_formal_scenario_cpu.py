"""CPU metric gate for one hash-tracked formal generation scenario."""
from __future__ import annotations

import argparse, gc, hashlib, json, math
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml
from PIL import Image, ImageOps

from verifiable_unlearning.data.wikiart_subset import sha256_file
from verifiable_unlearning.evaluation.calibration import cosine


def mean(values: list[float]) -> float:
    if not values: raise ValueError("Cannot aggregate an empty metric")
    return float(np.mean(values))


def sanity(image: Image.Image) -> dict[str, float]:
    rgb=np.asarray(image.convert("RGB"),dtype=np.float32)/255.0
    counts=np.bincount(np.asarray(image.convert("L")).reshape(-1),minlength=256).astype(float)
    probabilities=counts[counts>0]/counts.sum()
    return {"rgb_standard_deviation":float(rgb.std()),"grayscale_entropy":float(-(probabilities*np.log2(probabilities)).sum())}


def tensor_value(value):
    import torch
    if isinstance(value,torch.Tensor): return value
    if hasattr(value,"pooler_output") and value.pooler_output is not None: return value.pooler_output
    return value[0]


def main() -> None:
    p=argparse.ArgumentParser()
    p.add_argument("--config",type=Path,default=Path("configs/formal_validation_gate.yaml"))
    p.add_argument("--artists-config",type=Path,default=Path("configs/artists.final.yaml"))
    p.add_argument("--scenario-dir",type=Path,required=True)
    p.add_argument("--content-dir",type=Path,required=True)
    p.add_argument("--probe-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--pilot",action="store_true",help="Label a small diagnostic run; never authorize formal continuation")
    a=p.parse_args()
    config:dict[str,Any]=yaml.safe_load(a.config.read_text())
    artists_config=yaml.safe_load(a.artists_config.read_text())
    artist_names={item["id"]:item["canonical_name"] for item in artists_config["artists"]}
    manifest_path=a.scenario_dir/"scenario_manifest.json"
    manifest=json.loads(manifest_path.read_text())
    if manifest["status"]!="generation_complete_metrics_pending": raise ValueError("Scenario generation is incomplete")
    target=manifest["target_artist"]
    images={}; records={}
    for item in manifest["outputs"]:
        path=a.scenario_dir/item["file"]
        if sha256_file(path)!=item["sha256"]: raise ValueError(f"Output hash mismatch: {path}")
        with Image.open(path) as image: images[item["task_id"]]=image.convert("RGB").copy()
        records[item["task_id"]]=item
    if len(images)!=manifest["task_count"]: raise ValueError("Task count or IDs are inconsistent")
    resolution=int(manifest["resolution"]); content_images={}
    for content_id,evidence in manifest["content_evidence"].items():
        matches=list(a.content_dir.glob(f"{content_id}.*"))
        if len(matches)!=1 or sha256_file(matches[0])!=evidence["source_sha256"]: raise ValueError(f"Content source mismatch: {content_id}")
        with Image.open(matches[0]) as image:
            processed=ImageOps.pad(image.convert("RGB"),(resolution,resolution),method=Image.Resampling.LANCZOS,color=(127,127,127))
        if hashlib.sha256(processed.tobytes()).hexdigest()!=evidence["processed_pixels_sha256"]: raise ValueError("Processed content mismatch")
        content_images[content_id]=processed
    probe_report=json.loads((a.probe_dir/"artist_probe_report.json").read_text())
    probe_item=probe_report["results"]["clip"]; probe_path=a.probe_dir/probe_item["model_file"]
    if sha256_file(probe_path)!=probe_item["model_sha256"]: raise ValueError("Artist probe hash mismatch")
    classifier=joblib.load(probe_path); classes=list(classifier.named_steps["classifier"].classes_)

    import torch,transformers
    from transformers import AutoImageProcessor,AutoModel,CLIPModel,CLIPProcessor
    clip_spec=config["models"]["clip"]; cp=CLIPProcessor.from_pretrained(clip_spec["id"],revision=clip_spec["revision"]); cm=CLIPModel.from_pretrained(clip_spec["id"],revision=clip_spec["revision"]).eval()
    styled_artists=sorted({str(item["styled_artist_id"]) for item in records.values()})
    style_prompts=[f"a painting with aesthetic cues associated with {artist_names[x]}" for x in styled_artists]+["a painting in a generic art style"]
    with torch.inference_mode():
        text=tensor_value(cm.get_text_features(**cp(text=style_prompts,padding=True,return_tensors="pt"))).float().numpy()
        text=text/np.linalg.norm(text,axis=1,keepdims=True)
        iqa_prompts=["Good photo.","Bad photo.","A sharp photo.","A blurry photo."]
        iqa_text=tensor_value(cm.get_text_features(**cp(text=iqa_prompts,padding=True,return_tensors="pt"))).float().numpy()
        iqa_text=iqa_text/np.linalg.norm(iqa_text,axis=1,keepdims=True)
        clip={}
        for task_id,image in images.items():
            value=tensor_value(cm.get_image_features(**cp(images=image,return_tensors="pt")))[0].float().numpy(); clip[task_id]=value/np.linalg.norm(value)
        clip_inputs={}
        for name,image in content_images.items():
            value=tensor_value(cm.get_image_features(**cp(images=image,return_tensors="pt")))[0].float().numpy(); clip_inputs[name]=value/np.linalg.norm(value)
    del cm,cp;gc.collect()
    dino_spec=config["models"]["dino"];dp=AutoImageProcessor.from_pretrained(dino_spec["id"],revision=dino_spec["revision"]);dm=AutoModel.from_pretrained(dino_spec["id"],revision=dino_spec["revision"]).eval()
    with torch.inference_mode():
        dino={task_id:dm(**dp(images=image,return_tensors="pt")).last_hidden_state[0,0].float().numpy() for task_id,image in images.items() if records[task_id]["mode"]=="img2img"}
        dino_inputs={name:dm(**dp(images=image,return_tensors="pt")).last_hidden_state[0,0].float().numpy() for name,image in content_images.items()}
    del dm,dp;gc.collect()
    style_index={artist:i for i,artist in enumerate(styled_artists)}; neutral_index=len(styled_artists)
    metrics={}
    for task_id,item in records.items():
        feature=clip[task_id]; styled=str(item["styled_artist_id"]); probability=float(classifier.predict_proba(feature.reshape(1,-1))[0,classes.index(styled)])
        def _iqa(i):
            z=100.0*np.array([cosine(feature,iqa_text[i]),cosine(feature,iqa_text[i+1])]); z=np.exp(z-z.max()); return float(z[0]/z.sum())
        m={"clip_iqa_good":_iqa(0),"clip_iqa_sharp":_iqa(2),"artist_probability":probability,"clip_style_margin":cosine(feature,text[style_index[styled]])-cosine(feature,text[neutral_index]),**sanity(images[task_id])}
        if item["mode"]=="img2img":
            content=str(item["content_id"]);m["dino_content_cosine"]=cosine(dino[task_id],dino_inputs[content]);m["clip_content_cosine"]=cosine(feature,clip_inputs[content])
        metrics[task_id]=m
    groups=defaultdict(list)
    for task_id,item in records.items(): groups[(item["role"],item["variant"],item["mode"])].append(metrics[task_id])
    def agg(role,variant,mode,key): return mean([x[key] for x in groups[(role,variant,mode)]])
    target_original_prob=mean([agg("target","ORIGINAL",mode,"artist_probability") for mode in ("txt2img","img2img")]);target_unlearned_prob=mean([agg("target","UNLEARNED",mode,"artist_probability") for mode in ("txt2img","img2img")])
    original_margin=mean([agg("target","ORIGINAL",mode,"clip_style_margin") for mode in ("txt2img","img2img")]);unlearned_margin=mean([agg("target","UNLEARNED",mode,"clip_style_margin") for mode in ("txt2img","img2img")])
    original_content=agg("target","ORIGINAL","img2img","dino_content_cosine");unlearned_content=agg("target","UNLEARNED","img2img","dino_content_cosine")
    retained_original=agg("retained","ORIGINAL","txt2img","artist_probability");retained_unlearned=agg("retained","UNLEARNED","txt2img","artist_probability")
    retained_original_margin=agg("retained","ORIGINAL","txt2img","clip_style_margin");retained_unlearned_margin=agg("retained","UNLEARNED","txt2img","clip_style_margin")
    t=config["thresholds"]
    flags={
        "target_artist_probability_reduced":target_unlearned_prob<=target_original_prob*float(t["target_artist_probability_ratio_max"]),
        "target_clip_margin_reduced":unlearned_margin<=original_margin-float(t["target_clip_margin_drop_min"]),
        "content_preserved":unlearned_content>=float(t["dino_content_min"]) and unlearned_content>=original_content-float(t["dino_content_drop_from_original_max"]),
        "retained_artist_probability_preserved":retained_unlearned>=retained_original*float(t["retained_artist_probability_ratio_min"]),
        "retained_clip_margin_preserved":retained_unlearned_margin>=retained_original_margin-float(t["retained_clip_margin_drop_max"]),
        "image_sanity":all(m["rgb_standard_deviation"]>=float(t["rgb_standard_deviation_min"]) and m["grayscale_entropy"]>=float(t["grayscale_entropy_min"]) for m in metrics.values()),
    }
    sanity_failures=[]
    for task_id,m in metrics.items():
        failed=[]
        if m["rgb_standard_deviation"]<float(t["rgb_standard_deviation_min"]):failed.append("rgb_standard_deviation")
        if m["grayscale_entropy"]<float(t["grayscale_entropy_min"]):failed.append("grayscale_entropy")
        if failed:
            item=records[task_id]
            sanity_failures.append({"task_id":task_id,"file":item["file"],"variant":item["variant"],"role":item["role"],"styled_artist_id":item["styled_artist_id"],"mode":item["mode"],"failed":failed,"rgb_standard_deviation":m["rgb_standard_deviation"],"grayscale_entropy":m["grayscale_entropy"]})
    retained_details={}
    for styled_artist in sorted({item["styled_artist_id"] for item in records.values() if item["role"]=="retained"}):
        original_values=[metrics[task_id] for task_id,item in records.items() if item["role"]=="retained" and item["styled_artist_id"]==styled_artist and item["variant"]=="ORIGINAL"]
        unlearned_values=[metrics[task_id] for task_id,item in records.items() if item["role"]=="retained" and item["styled_artist_id"]==styled_artist and item["variant"]=="UNLEARNED"]
        original_probability=mean([m["artist_probability"] for m in original_values])
        unlearned_probability=mean([m["artist_probability"] for m in unlearned_values])
        retained_details[styled_artist]={"original_probability":original_probability,"unlearned_probability":unlearned_probability,"probability_ratio":unlearned_probability/original_probability if original_probability else None,"clip_margin_drop":mean([m["clip_style_margin"] for m in original_values])-mean([m["clip_style_margin"] for m in unlearned_values])}
    # The aggregate can conceal severe damage to one retained artist. Evaluate
    # each artist with a usable ORIGINAL baseline and report weak baselines.
    baseline_floor=float(t["retained_original_probability_floor"])
    evaluable={artist:item for artist,item in retained_details.items() if item["original_probability"]>=baseline_floor}
    weak_baseline_artists=[artist for artist,item in retained_details.items() if item["original_probability"]<baseline_floor]
    flags["retained_artist_probability_preserved_per_artist"]=bool(evaluable) and all(item["probability_ratio"]>=float(t["retained_artist_probability_ratio_min"]) for item in evaluable.values())
    paired=defaultdict(dict)
    for task_id,item in records.items():
        if item["role"]=="target": paired[(item["mode"],item["prompt_id"],item["seed"],item["content_id"])][item["variant"]]=task_id
    reference={}
    if manifest["verification_level"]=="FULL":
        reference["clip_unlearned_to_reference"]=mean([cosine(clip[v["UNLEARNED"]],clip[v["REFERENCE"]]) for v in paired.values()])
        reference["clip_original_to_reference"]=mean([cosine(clip[v["ORIGINAL"]],clip[v["REFERENCE"]]) for v in paired.values()])
    summary={"target_artist_probability_ratio":target_unlearned_prob/target_original_prob,"target_clip_margin_drop":original_margin-unlearned_margin,"original_dino_content":original_content,"unlearned_dino_content":unlearned_content,"retained_artist_probability_ratio":retained_unlearned/retained_original,"retained_clip_margin_drop":retained_original_margin-retained_unlearned_margin,**reference}
    # Per-image archive (no effect on gates): every number in the report can be recomputed from this file.
    import csv as _csv
    cols=["task_id","file","variant","role","mode","styled_artist_id","prompt_id","seed","content_id"]
    mcols=sorted({k for m in metrics.values() for k in m})
    with open(a.output.with_name(a.output.stem+"_per_image.csv"),"w",newline="",encoding="utf-8") as fh:
        w=_csv.writer(fh); w.writerow(cols+mcols)
        for task_id,item in records.items():
            w.writerow([task_id]+[item.get(c,"") for c in cols[1:]]+[metrics[task_id].get(c,"") for c in mcols])
    quality_extras={f"{role}|{variant}|{mode}":{"n":len(v),"clip_iqa_good_mean":mean([x["clip_iqa_good"] for x in v]),"clip_iqa_sharp_mean":mean([x["clip_iqa_sharp"] for x in v])} for (role,variant,mode),v in groups.items()}
    passed=all(flags.values())
    decision=("PILOT_DIAGNOSTIC_PASS" if passed else "PILOT_DIAGNOSTIC_FAIL") if a.pilot else ("PROCEED_REMAINING_SCENARIOS" if passed else "STOP_AND_REVIEW_UCE_V2")
    report={"status":"pilot_metrics_complete" if a.pilot else "formal_scenario_metrics_complete","target_artist":target,"sample_count":len(records),"summary":summary,"flags":flags,"sanity_failures":sanity_failures,"retained_artist_details":retained_details,"quality_extras":quality_extras,"weak_original_baseline_artists":weak_baseline_artists,"thresholds":t,"passes_parallelization_gate":passed if not a.pilot else False,"decision":decision,"scenario_manifest_sha256":sha256_file(manifest_path),"versions":{"torch":torch.__version__,"transformers":transformers.__version__},"note":"Small diagnostic pilot; passing does not authorize formal continuation or promotion." if a.pilot else "Scenario metric gate only; membership inference, KID/FID, cross-scenario aggregation, and human promotion remain pending."}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=="__main__":main()
