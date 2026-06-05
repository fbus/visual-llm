"""Service de tokenization utilisant le tokenizer HuggingFace."""

import os
import warnings

# Chemin local vers le tokenizer (offline)
_TOKENIZER_DIR = os.path.join(os.path.dirname(__file__), "qwen-tokenizer")

warnings.filterwarnings("ignore", message=".*PyTorch was not found.*")

from transformers import AutoTokenizer

_tokenizer = None

MODEL_NAME = _TOKENIZER_DIR


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    return _tokenizer


def tokenize(text: str) -> list[dict]:
    """Tokenize le texte et retourne une liste de {id, text}."""
    tokenizer = get_tokenizer()
    encoding = tokenizer(text, add_special_tokens=False)
    token_ids = encoding["input_ids"]

    results = []
    for tid in token_ids:
        token_text = tokenizer.decode([tid])
        results.append({"id": int(tid), "text": token_text})

    return results
