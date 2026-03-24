"""Service d'embedding déterministe basé sur un hash pseudo-aléatoire."""

import numpy as np

EMBEDDING_DIM = 64


def embed(token_id: int, dim: int = EMBEDDING_DIM) -> np.ndarray:
    """Embedding déterministe via un PRNG seedé par le token_id.

    Produit des vecteurs dispersés : deux token_ids proches numériquement
    ont des embeddings très différents, ce qui donne des matrices d'attention
    visuellement variées et pédagogiquement intéressantes.
    """
    rng = np.random.default_rng(seed=int(token_id))
    embedding = rng.standard_normal(dim).astype(np.float32)
    norm = np.linalg.norm(embedding)
    if norm > 1e-8:
        embedding = embedding / norm
    return embedding


def embed_tokens(tokens: list[dict]) -> list[dict]:
    """Ajoute le vecteur d'embedding à chaque token."""
    for token in tokens:
        vec = embed(token["id"])
        token["embedding"] = vec.tolist()
    return tokens
