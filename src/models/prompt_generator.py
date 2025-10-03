# src/models/prompt_generator.py
"""
Prompt generator for storyboard panels.

Functions:
 - split_into_beats(text, max_panels): simple sentence-based beat extractor
 - generate_panel_prompt(beat_text, emotion, style): create a visual prompt including camera/lighting directives
"""

import re
from typing import List

# Mapping a simplified set of emotions (you may adjust to match your classifier mapping)
EMOTION_TO_ADJECTIVES = {
    "joy":       {"mood": "joyful, smiling, warm",    "lighting": "soft warm sunlight",     "camera": "medium close-up"},
    "sadness":   {"mood": "somber, reflective",       "lighting": "muted low-contrast",     "camera": "close-up"},
    "anger":     {"mood": "tense, aggressive",        "lighting": "harsh shadows",          "camera": "low-angle shot"},
    "surprise":  {"mood": "shocked, wide-eyed",      "lighting": "dramatic rim light",     "camera": "close-up"},
    "fear":      {"mood": "anxious, fearful",        "lighting": "cold blue tint, low key", "camera": "wide-angle slightly tilted"},
    "neutral":   {"mood": "neutral, calm",           "lighting": "even lighting",          "camera": "wide shot"},
    "disgust":   {"mood": "repulsed, disgusted",     "lighting": "desaturated",            "camera": "medium shot"},
    "surprise":  {"mood": "startled, surprised",     "lighting": "high contrast",          "camera": "close-up"},
    # fallback
    "default":   {"mood": "emotional",               "lighting": "natural light",          "camera": "medium shot"},
}

STYLE_TEMPLATES = {
    "photorealistic": "photorealistic, cinematic, high detail, 4k",
    "comic":         "comic book style, inked outlines, halftone shading",
    "sketch":        "pencil sketch, loose lines, high contrast",
    "anime":         "anime style, clean lines, vibrant colors, dramatic expressions",
}

SIMPLE_EMOTION_NORMALIZATION = {
    # map classifier labels to simplified labels used in prompt adjectives
    "joy": "joy",
    "happiness": "joy",
    "sadness": "sadness",
    "anger": "anger",
    "annoyance": "anger",
    "surprise": "surprise",
    "fear": "fear",
    "disgust": "disgust",
    "neutral": "neutral",
    "negative": "neutral",
    # add other mappings as needed
}

def _normalize_emotion(label: str) -> str:
    if not label:
        return "default"
    l = label.lower()
    return SIMPLE_EMOTION_NORMALIZATION.get(l, l if l in EMOTION_TO_ADJECTIVES else "default")


def split_into_beats(text: str, max_panels: int = 5) -> List[str]:
    """
    Naive sentence-based beat splitter.
    - Splits on sentence punctuation.
    - If more sentences than max_panels, merges neighboring sentences uniformly.
    """
    if not isinstance(text, str):
        return []

    # Basic sentence split (keeps punctuation boundaries)
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    if len(sentences) == 0:
        return []

    # If fewer or equal to max_panels, use them
    if len(sentences) <= max_panels:
        return sentences

    # If too many, merge into max_panels chunks
    chunks = []
    per_chunk = len(sentences) / max_panels
    i = 0.0
    for panel_idx in range(max_panels):
        start = int(round(i))
        i += per_chunk
        end = int(round(i))
        if end <= start:
            end = start + 1
        chunk_sentences = sentences[start:end]
        chunks.append(" ".join(chunk_sentences))
    # If we accidentally have fewer or more, normalize
    if len(chunks) < max_panels:
        # append any remaining sentences
        remaining = sentences[sum(len(c.split()) for c in chunks):]
        if remaining:
            chunks[-1] = chunks[-1] + " " + " ".join(remaining)
    return chunks[:max_panels]


def generate_panel_prompt(beat_text: str, emotion_label: str, style: str = "photorealistic", extra_instructions: str = "") -> str:
    """
    Generate a textual prompt for an image model based on beat text and emotion label.
    - beat_text: short description of the beat (string)
    - emotion_label: predicted emotion label (string)
    - style: one of STYLE_TEMPLATES keys
    - extra_instructions: optional string appended to prompt (e.g., "no text, no watermarks")
    """
    normalized = _normalize_emotion(emotion_label)
    adj = EMOTION_TO_ADJECTIVES.get(normalized, EMOTION_TO_ADJECTIVES["default"])
    style_phrases = STYLE_TEMPLATES.get(style, STYLE_TEMPLATES["photorealistic"])

    # Build a balanced prompt
    # Include: beat description, mood adjectives, camera directive, lighting, style, and negative instructions if desired.
    prompt_parts = [
        f"{beat_text.strip().rstrip('.')}",
        f"{adj['mood']}",
        f"{style_phrases}",
        f"{adj['camera']}",
        f"{adj['lighting']}",
        "cinematic composition, rich details, story-driven"
    ]
    if extra_instructions:
        prompt_parts.append(extra_instructions)

    prompt = ", ".join([p for p in prompt_parts if p])
    # Append a short negative prompt to avoid common artifacts (will be used when supported by model)
    negative = "low quality, watermark, text, signature"
    return prompt, negative


# quick manual test
if __name__ == "__main__":
    sample = "A young woman sits at a bus stop, staring at a letter. Rain begins to fall."
    beats = split_into_beats(sample, max_panels=3)
    for b in beats:
        p, neg = generate_panel_prompt(b, emotion_label="sadness", style="photorealistic")
        print("BEAT:", b)
        print("PROMPT:", p)
        print("NEGATIVE:", neg)
        print("----")
