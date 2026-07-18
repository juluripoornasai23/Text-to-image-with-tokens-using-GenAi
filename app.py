"""
app.py
------
Streamlit front-end for the Text-to-Image Conversion project.

Shows the full pipeline to the user step by step:
    1. Raw text input
    2. Tokenization (tokens + token IDs)
    3. Embedding generation
    4. Final AI-generated image

Run with:
    streamlit run app.py
"""

import streamlit as st
from dotenv import load_dotenv

from tokenizer import tokenize_text
from utils.embeddings import generate_embeddings
from image_generator import generate_image, _MODEL_NAME as IMAGE_MODEL_NAME
from tokenizer import _MODEL_NAME as TOKENIZER_MODEL_NAME

load_dotenv()

st.set_page_config(page_title="Text-to-Image Conversion using Generative AI", layout="wide")

st.title("Text-to-Image Conversion using Generative AI")
st.caption(
    "Enter a prompt to see exactly how a generative AI system turns your "
    "words into tokens, then embeddings, then a final image."
)

# --------------------------------------------------------------------------
# Sidebar: theory + settings
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Generation Settings")
    steps = st.slider("Inference steps", min_value=10, max_value=50, value=30)
    guidance = st.slider("Guidance scale", min_value=1.0, max_value=15.0, value=7.5)
    seed = st.number_input("Seed (0 = random)", min_value=0, value=0, step=1)

    st.header("Theory: How this works")
    with st.expander("What are tokens?"):
        st.write(
            "Language and vision-language models can't read raw text. "
            "A tokenizer breaks the input string into sub-word pieces "
            "('tokens') drawn from a fixed vocabulary the model was "
            "trained on. Common words often become a single token; rarer "
            "or made-up words get split into smaller pieces."
        )
    with st.expander("What are token IDs?"):
        st.write(
            "Every token in the vocabulary has a unique integer index. "
            "The 'token ID' is just that index. This is the actual input "
            "the neural network receives - a sequence of integers, not text."
        )
    with st.expander("What are embeddings?"):
        st.write(
            "An embedding is a dense vector of numbers (hundreds of "
            "dimensions) produced by a trained network layer. Unlike a "
            "token ID, an embedding captures semantic meaning: prompts "
            "with similar meaning end up with similar embedding vectors. "
            "This is what lets the image model 'understand' the prompt."
        )
    with st.expander("Text understanding vs. image generation"):
        st.write(
            "Text understanding (tokenization + embeddings) figures out "
            "*what* the prompt means. Image generation is a separate "
            "process: a diffusion model uses that meaning as guidance "
            "while it gradually removes noise from a random starting "
            "image until a picture matching the prompt emerges."
        )
    with st.expander("How do diffusion models generate images?"):
        st.write(
            "Diffusion models start from pure random noise. Guided by the "
            "text embedding, a U-Net network predicts and removes a small "
            "amount of noise at each step, repeating for many steps until "
            "a clean image remains. A separate decoder (VAE) then converts "
            "this into the final pixel image."
        )

# --------------------------------------------------------------------------
# Main input
# --------------------------------------------------------------------------
prompt = st.text_input(
    "Enter your text prompt",
    placeholder="e.g. A futuristic city with flying cars at night",
)

generate_clicked = st.button("Generate Image", type="primary")

if generate_clicked:
    if not prompt.strip():
        st.warning("Please enter a text prompt first.")
    else:
        # ---------------- Step 1: Tokenization ----------------
        with st.spinner("Tokenizing text..."):
            tok_result = tokenize_text(prompt)

        st.subheader("A) Token Information")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Input Text**")
            st.code(tok_result["input_text"])
        with col2:
            st.markdown("**Tokens**")
            st.code("\n".join(tok_result["tokens"]))
        with col3:
            st.markdown("**Token IDs**")
            st.code("\n".join(str(t) for t in tok_result["token_ids"]))

        st.info(
            f"The model does not see the words above - it sees "
            f"{tok_result['num_tokens']} integers (the Token IDs). "
            "LLMs and text encoders operate purely on numerical "
            "representations, not raw text."
        )

        # ---------------- Step 2: Embeddings ----------------
        with st.spinner("Generating embeddings..."):
            emb_result = generate_embeddings(prompt)

        st.subheader("Text Embeddings")
        st.write(
            f"Each token is converted into a {emb_result['embedding_dim']}-"
            "dimensional vector capturing its semantic meaning. Below is a "
            "preview of the pooled sentence-level embedding (first 8 of "
            f"{emb_result['embedding_dim']} values):"
        )
        st.code(str(emb_result["preview"]))

        # ---------------- Step 3: Image Generation ----------------
        st.subheader("B) Generated Image")
        with st.spinner("Generating image with Stable Diffusion... this may take a while."):
            img_result = generate_image(
                prompt,
                num_inference_steps=steps,
                guidance_scale=guidance,
                seed=seed if seed != 0 else None,
            )

        st.image(img_result["image"], caption=prompt, use_container_width=True)
        st.success(f"Image saved to: {img_result['image_path']}")

        # ---------------- Step 4: Model info ----------------
        st.subheader("C) Model Information")
        st.write(f"**Tokenizer used:** `{TOKENIZER_MODEL_NAME}`")
        st.write(f"**Image generation model used:** `{img_result['model_used']}`")
else:
    st.write("Enter a prompt above and click **Generate Image** to run the full pipeline.")
