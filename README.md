# Text-to-Image Conversion using Generative AI

A Streamlit app that shows the **full pipeline** behind text-to-image generation,
not just the final picture: tokenization → token IDs → embeddings → diffusion
model → generated image.

## Pipeline Overview

```
User Input Text
      |
      v
Text Tokenization (CLIP tokenizer)
      |
      v
Token IDs / Tokens Display
      |
      v
Text Embeddings (CLIP text encoder)
      |
      v
Generative Image Model (Stable Diffusion)
      |
      v
Generated Image Output
```

## Project Structure

```
text-to-image-generation/
│── app.py                 # Streamlit UI - orchestrates the full pipeline
│── image_generator.py     # Stable Diffusion wrapper
│── tokenizer.py            # CLIP tokenizer wrapper
│── requirements.txt
│── README.md
│── .env                    # Model config / HF token (optional)
│
├── outputs/                # Generated images are saved here
│
└── utils/
    └── embeddings.py       # CLIP text-encoder embedding generation
```

## Setup

1. **Install dependencies** (Python 3.9+ recommended, GPU strongly recommended):

   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Configure the model** in `.env`:

   ```
   SD_MODEL_NAME=runwayml/stable-diffusion-v1-5
   HUGGINGFACE_TOKEN=your_token_here   # only needed for gated models
   ```

3. **Run the app**:

   ```bash
   streamlit run app.py
   ```

4. Open the local URL Streamlit prints (usually `http://localhost:8501`),
   enter a prompt, and click **Generate Image**.

> Note: The first run will download the Stable Diffusion weights
> (a few GB) from Hugging Face, so it needs an internet connection and
> some disk space. Generation is much faster with a CUDA-capable GPU;
> it will still run on CPU but slowly (several minutes per image).

## Example

**Input:** `A robot playing cricket in a stadium`

**Tokens:** `['<|startoftext|>', 'a</w>', 'robot</w>', 'playing</w>', 'cricket</w>', 'in</w>', 'a</w>', 'stadium</w>', '<|endoftext|>']`

**Token IDs:** a list of integers, one per token above (exact values depend
on the CLIP vocabulary).

**Embedding:** a 512-dimensional vector summarizing the meaning of the
whole prompt, e.g. `[0.234, 0.765, 0.342, ...]`.

**Generated Image:** an AI-created image of a robot playing cricket in a
stadium, saved to `outputs/`.

## Theory

### What are tokens?
Models don't read raw text. A tokenizer splits input text into smaller
sub-word units ("tokens") drawn from a fixed vocabulary the model was
trained on. Common whole words often become one token; rarer or unusual
words get split into multiple smaller tokens.

### How do LLMs / text encoders process text?
Every token is mapped to a unique integer (its "token ID") via a lookup
table (the vocabulary). The sequence of integers - not the original text -
is what actually gets passed into the neural network.

### What are token IDs?
Just the vocabulary index for each token. They're arbitrary integers with
no inherent meaning by themselves; two tokens with similar meaning can
have very different IDs.

### What are embeddings?
Embeddings are dense numerical vectors (e.g. 512 floats) produced by a
trained network layer. Unlike token IDs, embeddings do capture semantic
meaning - texts with similar meaning end up with embedding vectors that
are close together in vector space. This is what allows a downstream
model to "understand" the prompt.

### Text understanding vs. image generation
Text understanding (tokenizing + embedding) determines *what* the prompt
means. Image generation is a separate stage that uses that meaning as
conditioning/guidance while constructing a picture. They're distinct
models chained together in one pipeline.

### How do diffusion models generate images?
1. Start from an image made of pure random noise.
2. At each step, a U-Net predicts how much noise is present, conditioned
   on the text embedding.
3. That predicted noise is subtracted, slightly cleaning up the image.
4. Repeat for many steps (e.g. 30-50) until a coherent image remains.
5. A VAE decoder converts this from the model's compressed "latent space"
   into the final full-resolution pixel image.

## Technologies Used

- **Python**
- **PyTorch** - deep learning framework
- **Hugging Face Transformers** - CLIP tokenizer + text encoder
- **Hugging Face Diffusers** - Stable Diffusion pipeline
- **Streamlit** - web UI
- **Pillow** - image handling

## Models Used

- **Tokenizer / text encoder:** `openai/clip-vit-base-patch32` (CLIP) -
  the same text encoder Stable Diffusion uses internally.
- **Image generation:** `runwayml/stable-diffusion-v1-5` (configurable via
  `.env`).
