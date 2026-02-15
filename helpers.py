"""
Shared helper functions: model resolution, VRAM management, response formatting.
"""

import ollama

from config import DEFAULT_MODEL, MODEL_ROUTES


# ---------------------------------------------------------------------------
# Model resolution
# ---------------------------------------------------------------------------

def resolve_model(context_type: str = "", model_override: str = "") -> str:
    """Pick the best model: explicit override > context routing > default."""
    if model_override:
        return model_override
    return MODEL_ROUTES.get(context_type, DEFAULT_MODEL)


# ---------------------------------------------------------------------------
# VRAM manager — ensures clean model switching on limited VRAM
# ---------------------------------------------------------------------------

def get_loaded_models() -> list[str]:
    """Return list of currently loaded model names."""
    try:
        ps = ollama.ps()
        return [m.model for m in ps.models] if ps.models else []
    except Exception:
        return []


def unload_model(model_name: str) -> None:
    """Unload a model from VRAM by sending keep_alive=0."""
    try:
        ollama.generate(model=model_name, prompt="", keep_alive="0")
    except Exception:
        pass


def ensure_model_loaded(target_model: str) -> None:
    """Unload other models before loading target (VRAM constraint)."""
    loaded = get_loaded_models()
    for m in loaded:
        if m != target_model and m != target_model.split(":")[0]:
            unload_model(m)


# ---------------------------------------------------------------------------
# Response formatter — appends model metadata to every response
# ---------------------------------------------------------------------------

def format_response(text: str, model: str, eval_count: int = 0,
                    eval_duration: int = 0, extra: str = "") -> str:
    """Append model + performance metadata to a response."""
    parts = [text.strip()]
    meta_parts = [f"Model: {model}"]
    if eval_count and eval_duration:
        tokens_per_sec = eval_count / (eval_duration / 1e9)
        meta_parts.append(f"{tokens_per_sec:.1f} tok/s")
        meta_parts.append(f"{eval_count} tokens")
    if extra:
        meta_parts.append(extra)
    parts.append(f"\n\n---\n_[{' | '.join(meta_parts)}]_")
    return "\n".join(parts)
