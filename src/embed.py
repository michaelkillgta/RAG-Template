"""
embed.py — Embedding phase: Modal HTTP sidecar (preferred) or local BGE-M3 fallback.

If RAG_SIDECAR_URL is set in the environment the local model is never loaded;
each text is sent to the Modal endpoint as POST {"text": "..."} → {"embedding": [...]}.

If RAG_SIDECAR_URL is unset, behaviour is unchanged: BGE-M3 is loaded from
data/models/bge-m3/ and run on the local GPU.
"""

import os
import gc
import logging

import httpx

from config import BGE_M3_MODEL_PATH, RAG_SIDECAR_URL

logger = logging.getLogger(__name__)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_model():
    """
    Returns None when using the Modal sidecar (no local model needed).
    Returns a SentenceTransformer when running locally.
    """
    if RAG_SIDECAR_URL:
        logger.info("RAG_SIDECAR_URL set — skipping local BGE-M3 load, using Modal sidecar.")
        print(f"  Embedding sidecar: {RAG_SIDECAR_URL}")
        return None

    return _load_local_model()


def embed_chunks(texts: list[str], model) -> list[list[float]]:
    """
    Embed a list of texts.
    Routes to the Modal HTTP sidecar when model is None, otherwise uses the
    local SentenceTransformer.
    """
    if model is None:
        return _embed_via_sidecar(texts)
    return _embed_local(texts, model)


# ---------------------------------------------------------------------------
# Sidecar path
# ---------------------------------------------------------------------------

def _embed_via_sidecar(texts: list[str]) -> list[list[float]]:
    """POST each text to the Modal endpoint and collect embeddings."""
    embeddings = []
    with httpx.Client(timeout=30.0) as client:
        for text in texts:
            response = client.post(RAG_SIDECAR_URL, json={"text": text})
            response.raise_for_status()
            embeddings.append(response.json()["embedding"])
    return embeddings


# ---------------------------------------------------------------------------
# Local model path (unchanged behaviour)
# ---------------------------------------------------------------------------

def _load_local_model():
    import torch
    from sentence_transformers import SentenceTransformer

    if not BGE_M3_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"BGE-M3 model not found at {BGE_M3_MODEL_PATH}."
        )
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        free_gb = torch.cuda.mem_get_info()[0] / 1024**3
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {free_gb:.2f} GB free / {total_gb:.2f} GB total")

        if free_gb < 1.3:
            raise RuntimeError(
                f"Only {free_gb:.2f} GB VRAM free. BGE-M3 fp16 needs ~1.3 GB.\n"
                "Close other GPU-heavy apps (browser, games, other Python processes) and retry."
            )

        model = SentenceTransformer(
            str(BGE_M3_MODEL_PATH),
            device="cuda",
            model_kwargs={"torch_dtype": torch.float16},
        )
        print("  BGE-M3 loaded on GPU (fp16).")
        return model

    allow_cpu = os.environ.get("TESTBEE_ALLOW_CPU_EMBED", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if allow_cpu:
        from sentence_transformers import SentenceTransformer
        print(
            "  WARNING: TESTBEE_ALLOW_CPU_EMBED=1 — loading BGE-M3 on CPU (debug / emergency only)."
        )
        model = SentenceTransformer(str(BGE_M3_MODEL_PATH), device="cpu")
        print("  BGE-M3 loaded on CPU (fp32).")
        return model

    raise RuntimeError(
        "CUDA is not available to PyTorch, but this pipeline is configured for **GPU embedding only**.\n\n"
        "Your RTX 4060 is fine if `nvidia-smi` works — the usual cause is a **CPU-only** `torch` install.\n"
        "Reinstall PyTorch with CUDA in this venv (pick one, from project root):\n\n"
        '  .\\.venv\\Scripts\\python.exe -m pip install --upgrade torch torchvision torchaudio '
        "--index-url https://download.pytorch.org/whl/cu124\n\n"
        "Then verify:\n"
        '  .\\.venv\\Scripts\\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"\n\n'
        "Should print: True and your GPU name.\n"
        "Emergency CPU embed only: set TESTBEE_ALLOW_CPU_EMBED=1 in the environment."
    )


def _embed_local(texts: list[str], model) -> list[list[float]]:
    import torch
    batch_size = 16 if model.device.type == "cuda" else 4
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return embeddings.tolist()
