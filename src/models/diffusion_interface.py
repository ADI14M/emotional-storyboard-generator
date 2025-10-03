# src/models/diffusion_interface.py
"""
Diffusion interface: wrapper around Hugging Face Diffusers Stable Diffusion pipeline.

- Supports loading from a local directory (sd_model_path) or remote repo_id (HuggingFace hub).
- Uses fp16 when GPU available and pipeline supports it.
- Produces PIL images.

Note: Requires 'diffusers' and a matching 'torch' + CUDA environment for GPU acceleration.
If you don't have a local model, you can pass repo_id="runwayml/stable-diffusion-v1-5" (or another compatible checkpoint).
"""

import os
import torch
from typing import Optional
from PIL import Image
from tqdm import tqdm

# Local import guard in case diffusers isn't installed in user's env — we will still show a friendly error.
try:
    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
except Exception as e:
    StableDiffusionPipeline = None
    DPMSolverMultistepScheduler = None
    _diffusers_import_error = e

class DiffusionGenerator:
    def __init__(self, sd_model_path: Optional[str] = None, repo_id: Optional[str] = None, device: Optional[str] = None):
        """
        Initialize pipeline from sd_model_path (local) or repo_id (HuggingFace).
        At least one of sd_model_path or repo_id must be provided.
        """
        if StableDiffusionPipeline is None:
            raise ImportError("diffusers is not installed or failed to import. Install 'diffusers' and compatible 'torch'. Original error: {}".format(_diffusers_import_error))

        if sd_model_path is None and repo_id is None:
            raise ValueError("Provide sd_model_path (local) or repo_id (hub) to load model.")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pipeline = None
        model_source = sd_model_path if sd_model_path is not None else repo_id
        print(f"[DiffusionGenerator] Loading model from: {model_source} to device {self.device} ...")

        # Load
        if sd_model_path and os.path.isdir(sd_model_path):
            self.pipeline = StableDiffusionPipeline.from_pretrained(sd_model_path, torch_dtype=torch.float16 if self.device.startswith("cuda") else torch.float32)
        else:
            self.pipeline = StableDiffusionPipeline.from_pretrained(repo_id, torch_dtype=torch.float16 if self.device.startswith("cuda") else torch.float32)

        # Use a fast scheduler if available
        if DPMSolverMultistepScheduler is not None:
            self.pipeline.scheduler = DPMSolverMultistepScheduler.from_config(self.pipeline.scheduler.config)

        # Move to device
        self.pipeline = self.pipeline.to(self.device)

        # If running on GPU and pipeline supports it, enable memory efficient attention
        try:
            self.pipeline.enable_xformers_memory_efficient_attention()
        except Exception:
            pass  # it's optional

    def generate_image(self, prompt: str, negative_prompt: str = None,
                       height: int = 512, width: int = 512,
                       num_inference_steps: int = 20, guidance_scale: float = 7.5,
                       seed: Optional[int] = None) -> Image.Image:
        """
        Synthesize one image from a prompt. Returns a PIL.Image.
        """
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        # Some pipelines accept negative_prompt, others require additional args via call
        out = self.pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator
        )
        image = out.images[0]
        return image

    def batch_generate(self, prompts, negative_prompts=None, **kwargs):
        """
        Generate multiple images. Returns a list of PIL.Images.
        """
        results = []
        for i, p in enumerate(tqdm(prompts, desc="Generating images")):
            neg = None if negative_prompts is None else negative_prompts[i]
            img = self.generate_image(p, negative_prompt=neg, **kwargs)
            results.append(img)
        return results
