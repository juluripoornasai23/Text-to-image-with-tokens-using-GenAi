"""
tokenizer.py
------------
Handles text tokenization for the Text-to-Image pipeline.

We use the CLIP tokenizer (openai/clip-vit-base-patch32) because it is the
exact tokenizer used internally by Stable Diffusion's text encoder. This
keeps the "tokens shown to the user" consistent with the tokens actually
fed into the image generation model.

Key idea for the project write-up:
    LLMs / text encoders never see raw words. Every string is first split
    into sub-word "tokens" and each token is mapped to an integer ID from
    a fixed vocabulary. Those integer IDs are what the neural network
    actually processes.
"""

from transformers import CLIPTokenizer

# CLIP's tokenizer is loaded once and reused (loading is the slow part).
_MODEL_NAME = "openai/clip-vit-base-patch32"
_tokenizer = None


def get_tokenizer() -> CLIPTokenizer:
    """Lazily load and cache the CLIP tokenizer."""
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = CLIPTokenizer.from_pretrained(_MODEL_NAME)
    return _tokenizer


def tokenize_text(text: str) -> dict:
    """
    Convert raw text into human-readable tokens and their integer IDs.

    Args:
        text: The raw natural language prompt entered by the user.

    Returns:
        A dictionary with:
            - "input_text": the original string
            - "tokens": list of sub-word token strings (e.g. "cat</w>")
            - "token_ids": list of integer IDs corresponding to each token
            - "num_tokens": total token count (including special tokens)
    """
    tokenizer = get_tokenizer()

    # encode() gives us the integer IDs directly (this is what the model sees)
    token_ids = tokenizer.encode(text)

    # convert_ids_to_tokens lets us show the human-readable sub-word pieces
    tokens = tokenizer.convert_ids_to_tokens(token_ids)

    return {
        "input_text": text,
        "tokens": tokens,
        "token_ids": token_ids,
        "num_tokens": len(token_ids),
    }


if __name__ == "__main__":
    # Quick manual test: python tokenizer.py
    sample = "A robot playing cricket in a stadium"
    result = tokenize_text(sample)
    print("Input:", result["input_text"])
    print("Tokens:", result["tokens"])
    print("Token IDs:", result["token_ids"])
