# src/inference/infer_pipeline.py
"""
Full inference pipeline: text -> beats -> emotion -> prompt -> images -> save.

Usage (example):
python src/inference/infer_pipeline.py \
    --input_text "A boy finds an old photograph. He remembers his grandmother..." \
    --emotion_model_dir saved_model \
    --sd_repo_id runwayml/stable-diffusion-v1-5 \
    --out_dir outputs/storyboard1 \
    --num_panels 4
"""

import os
import json
import argparse
from pathlib import Path
from typing import List
from tqdm import tqdm

# local imports (ensure PYTHONPATH includes project root or run from project root)
from src.models.prompt_generator import split_into_beats, generate_panel_prompt
from src.models.emotion_classifier import EmotionClassifier

# diffusion may not be available in all envs; we will import lazily
from src.models.diffusion_interface import DiffusionGenerator

def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)

def build_storyboard(text: str, emotion_model_dir: str, sd_model_path: str = None, sd_repo_id: str = None,
                     out_dir: str = "outputs/storyboard", num_panels: int = 3, style: str = "photorealistic",
                     seed: int = None):
    """
    Main pipeline:
     - split into beats (num_panels)
     - load emotion classifier and predict per-beat emotion
     - generate prompts per beat
     - use diffusion generator to synthesize images
     - save images and metadata JSON
    """
    ensure_dir(out_dir)

    # 1) Beat extraction
    beats = split_into_beats(text, max_panels=num_panels)
    print(f"[Pipeline] Splitted into {len(beats)} beats.")

    # 2) Load emotion classifier
    print(f"[Pipeline] Loading EmotionClassifier from {emotion_model_dir} ...")
    emo = EmotionClassifier(model_dir=emotion_model_dir)

    # 3) Predict emotion for each beat
    beat_emotions = []
    print("[Pipeline] Predicting emotions for beats ...")
    for b in beats:
        pred = emo.predict(b, top_k=1)
        # If predict returns a dict or list-of-dicts, handle both
        if isinstance(pred, dict):
            label = pred.get("label", "neutral")
            score = pred.get("score", 0.0)
        elif isinstance(pred, list) or isinstance(pred, tuple):
            # when top_k>1 it may return list
            p0 = pred[0]
            label = p0.get("label", "neutral")
            score = p0.get("score", 0.0)
        else:
            label = str(pred)
            score = 0.0
        beat_emotions.append({"emotion": label, "score": float(score)})

    # 4) Generate prompts
    prompts = []
    negatives = []
    for b, e in zip(beats, beat_emotions):
        prompt, neg = generate_panel_prompt(b, emotion_label=e["emotion"], style=style, extra_instructions="")
        prompts.append(prompt)
        negatives.append(neg)

    # 5) Load diffusion model
    print("[Pipeline] Loading diffusion model ...")
    dg = DiffusionGenerator(sd_model_path=sd_model_path, repo_id=sd_repo_id)

    # 6) Generate images
    print("[Pipeline] Generating images ...")
    images = dg.batch_generate(prompts, negative_prompts=negatives, num_inference_steps=20, guidance_scale=7.5, seed=seed)

    # 7) Save outputs
    metadata = {
        "input_text": text,
        "num_panels": len(images),
        "panels": []
    }
    for idx, (img, beat, emo_dict, prompt, neg) in enumerate(zip(images, beats, beat_emotions, prompts, negatives), start=1):
        img_name = f"panel_{idx:02d}.png"
        img_path = os.path.join(out_dir, img_name)
        img.save(img_path)
        metadata["panels"].append({
            "panel_index": idx,
            "beat_text": beat,
            "emotion": emo_dict,
            "prompt": prompt,
            "negative_prompt": neg,
            "image_path": img_path
        })
        print(f"[Pipeline] Saved panel {idx} -> {img_path}")

    # Save metadata JSON
    meta_path = os.path.join(out_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"[Pipeline] Saved metadata to {meta_path}")

    return out_dir, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_text", type=str, help="Input story/scene text (wrap with quotes)", required=True)
    parser.add_argument("--emotion_model_dir", type=str,_
