"""
Core Ollama tools: chat, code review, code completion, explain, embed,
similarity search, structured extraction, summarize, model management, web fetch.
"""

import json
import math
import os

import ollama

from app import mcp
from config import MODEL_CAPABILITIES
from helpers import (
    ensure_model_loaded,
    format_response,
    get_loaded_models,
    resolve_model,
)


# ===================================================================
# ollama_chat — Flexible chat with auto model routing
# ===================================================================

@mcp.tool()
def ollama_chat(
    prompt: str,
    context_type: str = "general",
    system_prompt: str = "",
    model: str = "",
) -> str:
    """Chat with a local LLM. Auto-selects the best model based on context_type.

    context_type options:
      - "code"      → qwen2.5-coder:7b (code-focused tasks)
      - "reasoning" → qwen3:8b (deep analysis, uses thinking mode)
      - "general"   → mistral (default, general questions)
      - "fast"      → qwen3-nothink (quick answers, no thinking overhead)
      - "summarize" → mistral-16k (long text processing)
      - "lightweight" → gemma3:4b (fastest, smallest)

    Use 'model' to override automatic routing with any locally available model.
    """
    target = resolve_model(context_type, model)
    ensure_model_loaded(target)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    response = ollama.chat(model=target, messages=messages)
    return format_response(
        response.message.content, target,
        response.eval_count, response.eval_duration,
    )


# ===================================================================
# ollama_code_review — Code review with qwen2.5-coder
# ===================================================================

@mcp.tool()
def ollama_code_review(
    code: str,
    language: str = "",
    focus: str = "",
    model: str = "",
) -> str:
    """Review a code snippet using a code-specialized local model (qwen2.5-coder:7b by default).

    Provide the code, optionally the language and a focus area
    (e.g. 'security', 'performance', 'readability', 'bugs').
    """
    target = resolve_model("code", model)
    ensure_model_loaded(target)

    system = "You are an expert code reviewer. Be concise and actionable. List issues by severity."
    user_parts = [f"Review this code:\n```{language}\n{code}\n```"]
    if focus:
        user_parts.append(f"Focus on: {focus}")

    response = ollama.chat(
        model=target,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": "\n".join(user_parts)},
        ],
    )
    return format_response(
        response.message.content, target,
        response.eval_count, response.eval_duration,
    )


# ===================================================================
# ollama_code_complete — Fill-in-the-middle completion
# ===================================================================

@mcp.tool()
def ollama_code_complete(
    prefix: str,
    suffix: str = "",
    model: str = "",
) -> str:
    """Fill-in-the-middle code completion using qwen2.5-coder:7b.

    Provide the code BEFORE the cursor as 'prefix' and the code AFTER as 'suffix'.
    The model generates the code that goes between them.
    This is a unique capability — Claude cannot do fill-in-the-middle natively.
    """
    target = resolve_model("code", model)
    ensure_model_loaded(target)

    response = ollama.generate(
        model=target,
        prompt=prefix,
        suffix=suffix if suffix else None,
    )
    return format_response(
        response.response, target,
        response.eval_count, response.eval_duration,
    )


# ===================================================================
# ollama_explain_code — Structured JSON code explanation
# ===================================================================

@mcp.tool()
def ollama_explain_code(
    code: str,
    language: str = "",
    model: str = "",
) -> str:
    """Explain code with structured JSON output: summary, line-by-line breakdown, complexity, and potential issues.

    Returns valid JSON with guaranteed schema via constrained decoding.
    """
    target = resolve_model("code", model)
    ensure_model_loaded(target)

    schema = {
        "type": "object",
        "properties": {
            "summary": {"type": "string", "description": "One-paragraph summary of what the code does"},
            "line_by_line": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "lines": {"type": "string"},
                        "explanation": {"type": "string"},
                    },
                    "required": ["lines", "explanation"],
                },
            },
            "complexity": {"type": "string", "description": "Time and space complexity analysis"},
            "issues": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Potential bugs, edge cases, or improvements",
            },
        },
        "required": ["summary", "line_by_line", "complexity", "issues"],
    }

    prompt = f"Explain this {language} code in detail:\n```{language}\n{code}\n```"

    response = ollama.chat(
        model=target,
        messages=[
            {"role": "system", "content": "You are an expert code explainer. Produce structured JSON analysis."},
            {"role": "user", "content": prompt},
        ],
        format=schema,
    )

    try:
        parsed = json.loads(response.message.content)
        formatted = json.dumps(parsed, indent=2)
    except json.JSONDecodeError:
        formatted = response.message.content

    return format_response(
        formatted, target,
        response.eval_count, response.eval_duration,
    )


# ===================================================================
# ollama_embed — Generate embedding vectors
# ===================================================================

@mcp.tool()
def ollama_embed(
    text: str,
    model: str = "",
) -> str:
    """Generate an embedding vector for text or code using a local model.

    Returns the embedding as a JSON array. Use with ollama_similarity_search
    for zero-cost semantic search.

    Default model: mistral (4096-dim embeddings).
    """
    target = resolve_model("embed", model)
    ensure_model_loaded(target)

    response = ollama.embed(model=target, input=text)
    embedding = response.embeddings[0]

    return json.dumps({
        "embedding": embedding,
        "dimensions": len(embedding),
        "model": target,
    })


# ===================================================================
# ollama_similarity_search — Ranked semantic search
# ===================================================================

def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


@mcp.tool()
def ollama_similarity_search(
    query: str,
    candidates: list[str],
    top_k: int = 5,
    model: str = "",
) -> str:
    """Semantic similarity search: rank candidate texts by relevance to a query.

    Embeds the query and all candidates locally, then returns the top_k most
    similar candidates ranked by cosine similarity. Pure local computation, zero cost.

    Args:
        query: The search query text.
        candidates: List of text strings to rank against the query.
        top_k: Number of top results to return (default 5).
    """
    target = resolve_model("embed", model)
    ensure_model_loaded(target)

    all_texts = [query] + candidates
    response = ollama.embed(model=target, input=all_texts)
    embeddings = response.embeddings

    query_emb = embeddings[0]
    candidate_embs = embeddings[1:]

    scored = []
    for i, (text, emb) in enumerate(zip(candidates, candidate_embs)):
        sim = _cosine_similarity(query_emb, emb)
        scored.append({"rank": 0, "index": i, "similarity": round(sim, 4), "text": text})

    scored.sort(key=lambda x: x["similarity"], reverse=True)
    for rank, item in enumerate(scored[:top_k], 1):
        item["rank"] = rank

    result = {
        "query": query,
        "results": scored[:top_k],
        "model": target,
        "total_candidates": len(candidates),
    }
    return json.dumps(result, indent=2)


# ===================================================================
# ollama_extract_structured — JSON schema extraction
# ===================================================================

@mcp.tool()
def ollama_extract_structured(
    text: str,
    json_schema: dict,
    prompt: str = "",
    model: str = "",
) -> str:
    """Extract structured data from text into a user-provided JSON schema.

    Uses Ollama's constrained decoding to guarantee valid JSON output
    matching the provided schema. Great for parsing logs, extracting entities,
    converting unstructured text to structured data.

    Args:
        text: The input text to extract data from.
        json_schema: A JSON Schema dict describing the desired output structure.
        prompt: Optional additional instructions for the extraction.
        model: Optional model override.
    """
    target = resolve_model("general", model)
    ensure_model_loaded(target)

    user_msg = f"Extract structured data from the following text:\n\n{text}"
    if prompt:
        user_msg += f"\n\nAdditional instructions: {prompt}"

    response = ollama.chat(
        model=target,
        messages=[
            {"role": "system", "content": "You are a precise data extraction assistant. Extract information exactly as requested."},
            {"role": "user", "content": user_msg},
        ],
        format=json_schema,
    )

    try:
        parsed = json.loads(response.message.content)
        formatted = json.dumps(parsed, indent=2)
    except json.JSONDecodeError:
        formatted = response.message.content

    return format_response(
        formatted, target,
        response.eval_count, response.eval_duration,
    )


# ===================================================================
# ollama_summarize — Summarize large text with mistral-16k
# ===================================================================

@mcp.tool()
def ollama_summarize(
    text: str,
    style: str = "concise",
    model: str = "",
) -> str:
    """Summarize large text using mistral-16k (16k context window).

    Pre-process large files locally to save Claude API tokens.

    style options:
      - "concise"   — 2-3 sentence summary
      - "bullet"    — bullet point key takeaways
      - "technical" — technical summary preserving important details
      - "changelog" — summarize as a changelog of changes
    """
    target = resolve_model("summarize", model)
    ensure_model_loaded(target)

    style_prompts = {
        "concise": "Provide a concise 2-3 sentence summary.",
        "bullet": "Provide a bullet-point summary of the key takeaways.",
        "technical": "Provide a technical summary preserving important details, APIs, and architecture.",
        "changelog": "Summarize the changes as a structured changelog with categories (Added, Changed, Fixed, Removed).",
    }
    instruction = style_prompts.get(style, style_prompts["concise"])

    response = ollama.chat(
        model=target,
        messages=[
            {"role": "system", "content": f"You are a precise summarizer. {instruction}"},
            {"role": "user", "content": f"Summarize the following:\n\n{text}"},
        ],
    )
    return format_response(
        response.message.content, target,
        response.eval_count, response.eval_duration,
    )


# ===================================================================
# ollama_list_models — List local models with metadata
# ===================================================================

@mcp.tool()
def ollama_list_models() -> str:
    """List all locally available Ollama models with their sizes, capabilities, and load status.

    Shows which model is currently loaded in VRAM and its context length.
    """
    models = ollama.list()
    loaded = get_loaded_models()

    rows = []
    for m in models.models:
        name = m.model
        size_gb = m.size / (1024 ** 3)
        is_loaded = name in loaded

        details_str = ""
        if hasattr(m, "details") and m.details:
            d = m.details
            detail_parts = []
            if hasattr(d, "parameter_size") and d.parameter_size:
                detail_parts.append(d.parameter_size)
            if hasattr(d, "quantization_level") and d.quantization_level:
                detail_parts.append(d.quantization_level)
            details_str = ", ".join(detail_parts)

        capabilities = MODEL_CAPABILITIES.get(name, "")
        status = "LOADED" if is_loaded else ""

        rows.append(
            f"| {name} | {size_gb:.1f} GB | {details_str} | {capabilities} | {status} |"
        )

    header = "| Model | Size | Details | Capabilities | Status |\n|---|---|---|---|---|"
    return f"{header}\n" + "\n".join(rows)


# ===================================================================
# ollama_model_status — Current VRAM and model status
# ===================================================================

@mcp.tool()
def ollama_model_status() -> str:
    """Show currently loaded model(s), VRAM usage, context length, and auto-unload timer.

    Useful for checking what's in VRAM before running a task.
    """
    try:
        ps = ollama.ps()
    except Exception as e:
        return f"Error checking model status: {e}"

    if not ps.models:
        return "No models currently loaded in VRAM."

    parts = []
    for m in ps.models:
        size_gb = m.size / (1024 ** 3) if m.size else 0
        vram_gb = m.size_vram / (1024 ** 3) if m.size_vram else 0
        ctx = m.context_length if hasattr(m, "context_length") else "unknown"

        expires = ""
        if hasattr(m, "expires_at") and m.expires_at:
            remaining = (m.expires_at.replace(tzinfo=None) - __import__("datetime").datetime.utcnow()).total_seconds()
            if remaining > 0:
                mins = int(remaining // 60)
                secs = int(remaining % 60)
                expires = f"{mins}m {secs}s"
            else:
                expires = "expiring soon"

        details = ""
        if hasattr(m, "details") and m.details:
            d = m.details
            detail_parts = []
            if hasattr(d, "parameter_size") and d.parameter_size:
                detail_parts.append(d.parameter_size)
            if hasattr(d, "quantization_level") and d.quantization_level:
                detail_parts.append(d.quantization_level)
            details = " | ".join(detail_parts)

        parts.append(
            f"**{m.model}**\n"
            f"- Size: {size_gb:.1f} GB total, {vram_gb:.1f} GB VRAM\n"
            f"- Context length: {ctx}\n"
            f"- Details: {details}\n"
            f"- Auto-unload in: {expires}"
        )

    return "\n\n".join(parts)


# ===================================================================
# ollama_web_fetch — Fetch URL + optional local processing
# ===================================================================

@mcp.tool()
def ollama_web_fetch(
    url: str,
    prompt: str = "",
    model: str = "",
) -> str:
    """Fetch a URL and optionally process the content with a local model.

    Requires OLLAMA_API_KEY environment variable to be set (Ollama API key for web access).
    If no prompt is given, returns the raw fetched content.
    If a prompt is given, processes the content with the specified local model.
    """
    api_key = os.environ.get("OLLAMA_API_KEY", "")
    if not api_key:
        return "Error: OLLAMA_API_KEY environment variable is not set. Set it to enable web fetching via Ollama."

    try:
        client = ollama.Client(headers={"Authorization": f"Bearer {api_key}"})
        result = client.web_fetch(url=url)
    except Exception as e:
        return f"Error fetching URL: {e}"

    content = result.content if hasattr(result, "content") else str(result)

    if not prompt:
        return f"**Fetched from {url}:**\n\n{content}"

    target = resolve_model("general", model)
    ensure_model_loaded(target)

    response = ollama.chat(
        model=target,
        messages=[
            {"role": "system", "content": "You are a helpful assistant processing web content."},
            {"role": "user", "content": f"{prompt}\n\n---\nContent from {url}:\n{content}"},
        ],
    )
    return format_response(
        response.message.content, target,
        response.eval_count, response.eval_duration,
    )
