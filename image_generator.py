"""
image_generator.py
-------------------
Wraps a pretrained Stable Diffusion pipeline to turn a text prompt into an
image.

Pipeline (conceptually):

    Text Prompt
        |
        v
    Tokenizer            <- tokenizer.py handles this part for display
        |
        v
    Text Encoder (CLIP)  <- utils/embeddings.py handles this part for display
        |
        v
    Diffusion Model (U-Net denoising in latent space)
        |
        v
    VAE Image Decoder
        |
        v
    Generated Image

Note: `diffusers.StableDiffusionPipeline` runs the tokenizer + text encoder
+ U-Net + VAE decoder internally as one call. In this project we ALSO call
the tokenizer and text encoder separately (see tokenizer.py and
utils/embeddings.py) purely so we can *display* those intermediate steps
to the user - educational purpose, not a performance optimization.
"""

import os
import torch
from diffusers import StableDiffusionPipeline

_MODEL_NAME = os.getenv("SD_MODEL_NAME", "runwayml/stable-diffusion-v1-5")

_pipeline = None


def get_pipeline() -> StableDiffusionPipeline:
    """Lazily load and cache the Stable Diffusion pipeline."""
    global _pipeline
    if _pipeline is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        _pipeline = StableDiffusionPipeline.from_pretrained(
            _MODEL_NAME,
            torch_dtype=dtype,
            safety_checker=None,   # keep simple for an academic project
        )
        _pipeline = _pipeline.to(device)
    return _pipeline


def generate_image(
    prompt: str,
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    seed: int | None = None,
    output_dir: str = "outputs",
):
    """
    Generate an image from a text prompt using Stable Diffusion.

    Args:
        prompt: the natural language description.
        num_inference_steps: number of denoising steps (higher = better
            quality, slower). 25-50 is a good range.
        guidance_scale: how strongly the image should follow the prompt
            (classifier-free guidance). Typical range 5-12.
        seed: optional int for reproducible generations.
        output_dir: folder to save the generated PNG into.

    Returns:
        dict with:
            - "image": PIL.Image object
            - "image_path": path where the PNG was saved
            - "model_used": model name string
    """
    os.makedirs(output_dir, exist_ok=True)
    pipeline = get_pipeline()

    generator = None
    if seed is not None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=device).manual_seed(seed)

    result = pipeline(
        prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
    )
    image = result.images[0]

    # Save with a safe filename derived from the prompt
    safe_name = "_".join(prompt.lower().split())[:50]
    image_path = os.path.join(output_dir, f"{safe_name}.png")
    image.save(image_path)

    return {
        "image": image,
        "image_path": image_path,
        "model_used": _MODEL_NAME,
    }


if __name__ == "__main__":
    out = generate_image("A robot playing cricket in a stadium")
    print("Saved image to:", out["image_path"])
