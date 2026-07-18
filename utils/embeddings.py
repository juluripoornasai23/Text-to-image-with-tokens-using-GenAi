"""
utils/embeddings.py
--------------------
Generates numerical embeddings from tokenized text using CLIP's text encoder
(the same text encoder Stable Diffusion uses to condition image generation).

Theory (for the report / UI explanation):
    Token IDs alone are just arbitrary integers looked up in a vocabulary
    table - they carry no meaning by themselves. An "embedding" is a dense
    vector (e.g. 512 floating point numbers) produced by a trained neural
    network layer that DOES capture semantic meaning. Words with similar
    meaning end up with embedding vectors that are close together in this
    high-dimensional space. This is what allows the diffusion model to
    "understand" the prompt well enough to generate a matching image.
"""

import torch
from transformers import CLIPTextModel, CLIPTokenizer

_MODEL_NAME = "openai/clip-vit-base-patch32"

_text_encoder = None
_tokenizer = None


def _load_models():
    """Lazily load and cache the CLIP tokenizer + text encoder."""
    global _text_encoder, _tokenizer
    if _text_encoder is None:
        _tokenizer = CLIPTokenizer.from_pretrained(_MODEL_NAME)
        _text_encoder = CLIPTextModel.from_pretrained(_MODEL_NAME)
        _text_encoder.eval()
    return _tokenizer, _text_encoder


def generate_embeddings(text: str) -> dict:
    """
    Convert text into contextual embeddings using CLIP's text encoder.

    Args:
        text: raw natural language prompt.

    Returns:
        dict with:
            - "last_hidden_state": full sequence embedding tensor
              (shape: [seq_len, hidden_dim]) as a nested list
            - "pooled_embedding": single vector summarizing the whole
              prompt (shape: [hidden_dim]) as a list of floats
            - "embedding_dim": size of each embedding vector
            - "preview": first few values of the pooled embedding, for
              display purposes in the UI
    """
    tokenizer, text_encoder = _load_models()

    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)

    with torch.no_grad():
        outputs = text_encoder(**inputs)

    last_hidden_state = outputs.last_hidden_state[0]  # [seq_len, hidden_dim]
    pooled_embedding = outputs.pooler_output[0]         # [hidden_dim]

    pooled_list = pooled_embedding.tolist()

    return {
        "last_hidden_state": last_hidden_state.tolist(),
        "pooled_embedding": pooled_list,
        "embedding_dim": len(pooled_list),
        "preview": [round(v, 4) for v in pooled_list[:8]],
    }


if __name__ == "__main__":
    result = generate_embeddings("a cat sitting on a chair")
    print("Embedding dimension:", result["embedding_dim"])
    print("Preview (first 8 values):", result["preview"])
