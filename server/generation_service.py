"""Token generation service — produces tokens one by one.

The LLM generates one token at a time. The attention matrix grows
with each generated token (N×N → (N+1)×(N+1)).
"""

import numpy as np
from server.embedding_service import embed, EMBEDDING_DIM
from server.attention_service import softmax, compute_attention_row

SEED = 42

# Output projection matrix (fixed)
_rng_out = np.random.default_rng(seed=SEED + 500)
Wout = _rng_out.standard_normal((EMBEDDING_DIM, EMBEDDING_DIM)).astype(np.float32) * 0.1

# Target output for demo
TARGET_OUTPUT = "This is a dummy demo. Hello world!"


def generate_token(
    attention_matrix: np.ndarray,
    context_token_ids: list[int],
    step: int,
    tokenizer
) -> dict:
    """Generates the next token based on the current attention matrix.

    Uses the last row of the matrix + projection onto the vocabulary.
    Biases towards the target output.

    Returns:
        {candidates: [{id, text, probability}], chosen: {id, text}}
    """
    from server.tokenizer_service import tokenize as tokenize_text

    n_context = len(context_token_ids)

    # Tokenize the target output
    target_tokens = tokenize_text(TARGET_OUTPUT)
    target_ids = [t["id"] for t in target_tokens]

    if step < len(target_ids):
        target_id = target_ids[step]
        target_text = target_tokens[step]["text"]
    else:
        target_id = tokenizer.eos_token_id or 0
        target_text = "<end>"

    # Alternative candidates
    rng = np.random.default_rng(seed=SEED + step)

    alternative_pool_texts = [
        "le", "la", "les", "un", "une", "de", "du", "des", "et", "ou",
        "est", "se", "va", "pas", "que", "qui", "ne", "en", "ce", "dans",
        "pour", "sur", "avec", "par", "tout", "plus", "bien", "mais", "comme",
        "fait", "sans", "dire", "peut", "elle", "nous", "vous", "ils", "bon",
        "The", "is", "to", "and", "of", "a", "in", "that", "it", "was",
    ]

    alt_candidates = []
    seen_ids = {target_id}
    for alt_text in alternative_pool_texts:
        alt_tokens = tokenize_text(alt_text)
        if alt_tokens and alt_tokens[0]["id"] not in seen_ids:
            alt_candidates.append(alt_tokens[0])
            seen_ids.add(alt_tokens[0]["id"])
        if len(alt_candidates) >= 20:
            break

    rng.shuffle(alt_candidates)
    alternatives = alt_candidates[:3]

    # Effective last row of the attention matrix
    last_row_idx = n_context - 1
    last_row = attention_matrix[last_row_idx, :]

    all_candidates = [{"id": target_id, "text": target_text}] + alternatives
    logits = []
    for c in all_candidates:
        emb = embed(c["id"])
        context_embs = np.array([embed(tid) for tid in context_token_ids])
        weights = last_row[:n_context].copy()
        # Only use non-negative weights (causal part)
        weights = np.where(weights >= 0, weights, 0)
        if np.sum(np.abs(weights)) < 1e-8:
            weights = np.ones(n_context) / n_context
        weighted_context = weights[:, None] * context_embs
        context_vec = weighted_context.sum(axis=0)
        score = float(np.dot(Wout @ context_vec, emb))
        logits.append(score)

    logits = np.array(logits, dtype=np.float32)
    logits[0] += 2.0  # Bias towards the target token

    probs = softmax(logits)

    candidates_with_prob = []
    for i, c in enumerate(all_candidates):
        candidates_with_prob.append({
            "id": c["id"],
            "text": c["text"],
            "probability": round(float(probs[i]), 4)
        })
    candidates_with_prob.sort(key=lambda x: x["probability"], reverse=True)

    chosen = {"id": target_id, "text": target_text}

    return {
        "candidates": candidates_with_prob[:4],
        "chosen": chosen,
    }


def recalculate_with_new_token(
    attention_matrix: np.ndarray,
    token_vectors: np.ndarray,
    new_token_id: int
) -> tuple[np.ndarray, np.ndarray]:
    """Adds a token to the attention matrix and applies a KV cache variation.

    1. Grows the matrix from N×N to (N+1)×(N+1).
    2. Computes the new attention row for the new token.
    3. Applies ±10% variation on existing values.

    Returns:
        (new_matrix, new_token_vectors)
    """
    old_n = attention_matrix.shape[0]
    new_n = old_n + 1

    # Extend token vectors
    new_embedding = embed(new_token_id)
    new_vectors = np.vstack([token_vectors, new_embedding.reshape(1, -1)])

    # Create new matrix (N+1)×(N+1)
    new_matrix = np.full((new_n, new_n), -1.0, dtype=np.float32)

    # Copy old values
    for i in range(old_n):
        for j in range(old_n):
            new_matrix[i][j] = attention_matrix[i][j]
        # The new column for old rows is masked (-1)
        # because j=new_n-1 > i for all old rows (causal mask)

    # Calculate new row: the new token attends to all tokens
    new_row = compute_attention_row(
        [new_vectors[j] for j in range(new_n)],
        new_n - 1
    )
    for j in range(len(new_row)):
        new_matrix[new_n - 1][j] = float(new_row[j])

    # Apply ±10% variation on existing values (simulates KV cache)
    rng = np.random.default_rng(seed=SEED + new_n)
    for i in range(old_n):
        for j in range(old_n):
            if new_matrix[i][j] >= 0:
                variation = 1.0 + rng.uniform(-0.1, 0.1)
                new_matrix[i][j] *= variation
        # Re-normalize the row
        positive_mask = new_matrix[i, :] >= 0
        row_sum = new_matrix[i, positive_mask].sum()
        if row_sum > 1e-8:
            new_matrix[i, positive_mask] /= row_sum

    return new_matrix, new_vectors
