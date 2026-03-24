"""Service d'attention — calcul de la matrice d'attention causale (Layer 1).

La matrice est dynamique N×N où N = nombre de tokens du prompt.
Le masque causal fait que le token i ne regarde que les tokens j ≤ i,
produisant une matrice triangulaire inférieure.

Le calcul utilise un hash déterministe des paires de vecteurs pour produire
des patterns visuellement variés et non-répétitifs dans la heatmap.
"""

import numpy as np
import hashlib
from server.embedding_service import EMBEDDING_DIM

SEED = 42


def softmax(x: np.ndarray) -> np.ndarray:
    """Softmax numériquement stable."""
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / (e.sum(axis=-1, keepdims=True) + 1e-8)


def _hash_pair(vec_i: np.ndarray, vec_j: np.ndarray, i_idx: int, j_idx: int, salt: int = 0) -> float:
    """Hash déterministe d'une paire de vecteurs → float dans [0, 1].

    Combine quelques composantes des deux vecteurs + les indices + un salt en un hash
    qui produit une valeur pseudo-aléatoire mais reproductible.
    Les indices (i_idx, j_idx) empêchent la diagonale d'être systématiquement favorisée.
    """
    # Prendre 8 composantes espacées de chaque vecteur pour le hash
    indices = [0, 7, 15, 23, 31, 39, 47, 55]
    parts_i = tuple(round(float(vec_i[k % len(vec_i)]), 4) for k in indices)
    parts_j = tuple(round(float(vec_j[k % len(vec_j)]), 4) for k in indices)
    # Inclure les indices dans la clé pour éviter que (i,i) soit toujours identique
    key = f"{parts_i}|{parts_j}|{i_idx}|{j_idx}|{salt}".encode()
    h = hashlib.sha256(key).digest()
    # Convertir les 4 premiers bytes en un float [0, 1]
    val = int.from_bytes(h[:4], "big") / 0xFFFFFFFF
    return val


def compute_attention_row(embeddings: list[np.ndarray], row_index: int,
                          salt: int = 0,
                          temperature: float = 0.25) -> np.ndarray:
    """Calcule une ligne de la matrice d'attention pour le token row_index.

    Utilise un hash déterministe de chaque paire (token_i, token_j) pour
    produire des scores variés et non-répétitifs. Les indices sont inclus
    pour éviter une concentration artificielle sur la diagonale.
    La température contrôle le contraste après softmax.
    """
    n = row_index + 1
    scores = np.zeros(n, dtype=np.float32)

    for j in range(n):
        # Score de base : hash de la paire de vecteurs avec indices
        raw = _hash_pair(embeddings[row_index], embeddings[j], 
                        i_idx=row_index, j_idx=j, salt=salt)
        # Transformer [0,1] en score centré [-1, 1]
        scores[j] = (raw - 0.5) * 2.0

    scores = scores / temperature
    attention = softmax(scores)
    return attention


def compute_attention_step(embeddings_list: list[list[float]], step: int) -> dict:
    """Calcule la matrice d'attention causale jusqu'au token `step` (inclus).

    Retourne une matrice N×N (N = nombre total de tokens) avec :
    - Les lignes 0..step remplies (triangulaire inférieure)
    - Les lignes step+1..N-1 laissées à None (pas encore calculées)
    """
    total_n = len(embeddings_list)
    n = min(step + 1, total_n)
    embeddings = [np.array(e, dtype=np.float32) for e in embeddings_list]

    # Matrice N×N initialisée à None (sérialisée comme null en JSON)
    matrix = [[None] * total_n for _ in range(total_n)]

    for i in range(n):
        row = compute_attention_row(embeddings, i)
        for j in range(len(row)):
            matrix[i][j] = round(float(row[j]), 6)
        # Cellules masquées (au-dessus de la diagonale) → -1 (convention pour "masked")
        for j in range(len(row), total_n):
            matrix[i][j] = -1.0

    return {
        "matrix": matrix,
        "cursor": n - 1,
        "matrix_size": total_n
    }


def compute_attention_all(embeddings_list: list[list[float]]) -> dict:
    """Calcule la matrice d'attention complète (toutes les lignes)."""
    n = len(embeddings_list)
    return compute_attention_step(embeddings_list, n - 1)
