"""Service des layers — recalcul d'attention et MLP par couche.

Chaque layer :
1. Recalcule la matrice d'attention avec une matrice de mélange propre au layer.
2. Applique un MLP (feedforward) qui transforme chaque vecteur de token indépendamment.

Le masque causal (triangulaire) est conservé à chaque layer.
"""

import numpy as np
from server.embedding_service import EMBEDDING_DIM
from server.attention_service import softmax, compute_attention_row

NUM_LAYERS = 6
MLP_HIDDEN = 256

# Pré-générer les poids pour chaque layer
_layer_weights = {}

for _l in range(NUM_LAYERS):
    # Wff1, Wff2 pour le MLP — seed = 100 + layer_index
    _rng_mlp = np.random.default_rng(seed=100 + _l)
    wff1 = _rng_mlp.standard_normal((MLP_HIDDEN, EMBEDDING_DIM)).astype(np.float32) * 0.1
    wff2 = _rng_mlp.standard_normal((EMBEDDING_DIM, MLP_HIDDEN)).astype(np.float32) * 0.1

    _layer_weights[_l] = {"Wff1": wff1, "Wff2": wff2}


def recalculate_attention(token_vectors: np.ndarray, layer_index: int) -> np.ndarray:
    """Recalcule la matrice d'attention N×N à partir des vecteurs courants.

    Utilise la matrice de mélange propre au layer pour projeter les queries.
    Le masque causal est appliqué : token i ne voit que j ≤ i.

    Returns:
        Matrice d'attention N×N (triangulaire inférieure, valeurs [0,1]).
    """
    idx = layer_index % NUM_LAYERS

    n = token_vectors.shape[0]
    embeddings = [token_vectors[i] for i in range(n)]
    matrix = np.full((n, n), -1.0, dtype=np.float32)

    # Salt différent par layer → patterns d'attention différents
    salt = 1000 + idx * 137
    # Température légèrement différente par layer
    temperature = 0.20 + 0.04 * idx

    for i in range(n):
        row = compute_attention_row(embeddings, i, salt=salt, temperature=temperature)
        for j in range(len(row)):
            matrix[i][j] = float(row[j])

    return matrix

def apply_mlp(token_vectors: np.ndarray, layer_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Applique le MLP (feedforward) sur chaque vecteur de token indépendamment.

    h_i = ReLU(Wff1^(l) · v_i)
    v_i' = Wff2^(l) · h_i
    v_i'' = normalize(v_i' + v_i)  (skip connection + L2 normalization)

    Returns:
        (new_token_vectors, variation_matrix):
        - new_token_vectors: les vecteurs transformés
        - variation_matrix: matrice d'attention légèrement modifiée (±5-10%)
    """
    idx = layer_index % NUM_LAYERS
    Wff1 = _layer_weights[idx]["Wff1"]
    Wff2 = _layer_weights[idx]["Wff2"]

    n = token_vectors.shape[0]
    new_vectors = np.zeros_like(token_vectors)

    for i in range(n):
        v = token_vectors[i]
        h = np.maximum(0, Wff1 @ v)  # ReLU
        v_prime = Wff2 @ h
        v_out = v_prime + v  # skip connection
        norm = np.linalg.norm(v_out)
        if norm > 1e-8:
            v_out = v_out / norm
        new_vectors[i] = v_out

    return new_vectors


def matrix_to_serializable(matrix: np.ndarray) -> list[list]:
    """Convertit la matrice numpy en liste de listes sérialisable.

    -1.0 → -1 (masked), valeurs positives arrondies à 6 décimales.
    """
    n = matrix.shape[0]
    result = []
    for i in range(n):
        row = []
        for j in range(n):
            v = matrix[i][j]
            if v < 0:
                row.append(-1.0)
            else:
                row.append(round(float(v), 6))
        result.append(row)
    return result


def apply_variation(matrix: np.ndarray, seed: int = 0) -> np.ndarray:
    """Applique une variation aléatoire ±5-10% sur les valeurs positives de la matrice.

    Utilisé après le MLP pour montrer visuellement l'impact sur l'attention.
    """
    rng = np.random.default_rng(seed=seed)
    result = matrix.copy()
    n = result.shape[0]

    for i in range(n):
        for j in range(n):
            if result[i][j] >= 0:
                variation = 1.0 + rng.uniform(-0.1, 0.1)
                result[i][j] *= variation

        # Re-normalize each row (softmax-like: ensure sum = 1 for causal part)
        positive_mask = result[i, :] >= 0
        row_sum = result[i, positive_mask].sum()
        if row_sum > 1e-8:
            result[i, positive_mask] /= row_sum

    return result
