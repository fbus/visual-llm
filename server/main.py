"""FastAPI application — Visual LLM demo server.

Maintains a single session state in memory (demo tool, not multi-user).
"""

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import numpy as np
import os

from server.tokenizer_service import tokenize, get_tokenizer
from server.embedding_service import embed_tokens, embed, EMBEDDING_DIM
from server.attention_service import compute_attention_step, compute_attention_all
from server.layers_service import (
    recalculate_attention,
    apply_mlp,
    apply_variation,
    matrix_to_serializable,
    NUM_LAYERS,
)
from server.generation_service import (
    generate_token as gen_token,
    recalculate_with_new_token,
)

app = FastAPI(title="Visual LLM")

# Servir les fichiers statiques
static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")


# ── Session State ──────────────────────────────────────────


class SessionState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.tokens: list[dict] = []
        self.token_vectors: np.ndarray | None = None
        self.attention_matrix: np.ndarray | None = None
        self.current_layer: int = 0
        self.max_layers: int = NUM_LAYERS
        self.generated_tokens: list[int] = []
        self.gen_step: int = 0


session = SessionState()


# ── Pydantic Models ────────────────────────────────────────


class TokenizeRequest(BaseModel):
    text: str


class AttentionStepRequest(BaseModel):
    tokens: list[dict]
    step: int


class AttentionAllRequest(BaseModel):
    tokens: list[dict]


# ── Routes ─────────────────────────────────────────────────


@app.get("/")
async def index():
    return FileResponse(os.path.join(static_dir, "index.html"))


@app.post("/api/tokenize")
async def api_tokenize(req: TokenizeRequest):
    tokens = tokenize(req.text)
    tokens = embed_tokens(tokens)

    session.tokens = tokens
    session.token_vectors = np.array(
        [t["embedding"] for t in tokens], dtype=np.float32
    )
    session.attention_matrix = None
    session.current_layer = 0
    session.generated_tokens = []
    session.gen_step = 0

    return {"tokens": tokens}


@app.post("/api/attention/step")
async def api_attention_step(req: AttentionStepRequest):
    embeddings = [t["embedding"] for t in req.tokens]
    result = compute_attention_step(embeddings, req.step)

    n = len(embeddings)
    mat = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            v = result["matrix"][i][j]
            if v is not None:
                mat[i][j] = v
            else:
                mat[i][j] = -2.0
    session.attention_matrix = mat

    return result


@app.post("/api/attention/all")
async def api_attention_all(req: AttentionAllRequest):
    embeddings = [t["embedding"] for t in req.tokens]
    result = compute_attention_all(embeddings)

    n = len(embeddings)
    mat = np.full((n, n), -1.0, dtype=np.float32)
    for i in range(n):
        for j in range(n):
            v = result["matrix"][i][j]
            if v is not None:
                mat[i][j] = v
    session.attention_matrix = mat

    return result


@app.post("/api/layers/attention")
async def api_layers_attention():
    if session.token_vectors is None:
        return {"error": "No tokens loaded"}

    matrix = recalculate_attention(session.token_vectors, session.current_layer)
    session.attention_matrix = matrix

    return {
        "matrix": matrix_to_serializable(matrix),
        "layer": session.current_layer,
    }


@app.post("/api/layers/mlp")
async def api_layers_mlp():
    if session.token_vectors is None:
        return {"error": "No tokens loaded"}
    if session.attention_matrix is None:
        return {"error": "No attention matrix computed"}

    new_vectors = apply_mlp(session.token_vectors, session.current_layer)
    session.token_vectors = new_vectors

    varied_matrix = apply_variation(
        session.attention_matrix,
        seed=200 + session.current_layer,
    )
    session.attention_matrix = varied_matrix

    session.current_layer += 1

    return {
        "matrix": matrix_to_serializable(varied_matrix),
        "layer": session.current_layer,
        "total_layers": session.max_layers,
    }


@app.post("/api/generate/token")
async def api_generate_token():
    if session.attention_matrix is None:
        return {"error": "No attention matrix"}

    tokenizer = get_tokenizer()
    context_ids = [t["id"] for t in session.tokens] + session.generated_tokens

    result = gen_token(
        session.attention_matrix,
        context_ids,
        session.gen_step,
        tokenizer,
    )

    session.generated_tokens.append(result["chosen"]["id"])
    session.gen_step += 1

    return result


@app.post("/api/generate/recalculate")
async def api_generate_recalculate():
    if session.attention_matrix is None or not session.generated_tokens:
        return {"error": "Nothing to recalculate"}

    last_token_id = session.generated_tokens[-1]

    new_matrix, new_vectors = recalculate_with_new_token(
        session.attention_matrix,
        session.token_vectors,
        last_token_id,
    )

    session.attention_matrix = new_matrix
    session.token_vectors = new_vectors

    return {
        "matrix": matrix_to_serializable(new_matrix),
        "size": new_matrix.shape[0],
    }


@app.post("/api/reset")
async def api_reset():
    session.reset()
    return {"ok": True}


@app.on_event("startup")
async def startup():
    get_tokenizer()
