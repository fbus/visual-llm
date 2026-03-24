"""Service de tokenization utilisant le tokenizer HuggingFace."""

import os
import warnings

# Utiliser le miroir HF si le site principal est bloqué
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# Supprimer le warning symlinks sur Windows
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

warnings.filterwarnings("ignore", message=".*PyTorch was not found.*")

from transformers import AutoTokenizer

_tokenizer = None

MODEL_NAME = "Qwen/Qwen3.5-4B"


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
