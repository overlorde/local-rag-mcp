"""
RAG tools: index, query, status, forget.
Persistent per-project vector search over codebases using ChromaDB + Ollama embeddings.
"""

import hashlib
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import ollama

from app import mcp
from chunking import ChunkInfo, chunk_file
from config import (
    INDEXABLE_EXTENSIONS,
    MAX_FILE_SIZE,
    MAX_PDF_FILE_SIZE,
    RAG_COLLECTION_NAME,
    SKIP_DIRS,
)
from helpers import ensure_model_loaded, resolve_model
from rag import (
    chunk_id,
    close_chroma_client,
    embed_batch,
    get_chroma_client,
    get_or_create_collection,
    load_index_meta,
    save_index_meta,
)


# ===================================================================
# rag_index — Index a project into ChromaDB
# ===================================================================

@mcp.tool()
def rag_index(
    project_dir: str,
    file_extensions: list[str] | None = None,
    reindex: bool = False,
) -> str:
    """Index a project directory for RAG: walk files, chunk code, embed, store in ChromaDB.

    Creates a .rag/ directory inside the project for persistent vector storage.
    Subsequent calls skip already-indexed files unless reindex=True.

    Args:
        project_dir: Absolute path to the project root directory.
        file_extensions: Optional list of extensions to include (e.g. [".py", ".c"]).
                        If not provided, all known code/text extensions are indexed.
        reindex: If True, delete existing index and rebuild from scratch.
    """
    project_dir = os.path.abspath(project_dir)
    if not os.path.isdir(project_dir):
        return f"Error: '{project_dir}' is not a valid directory."

    rag_dir = os.path.join(project_dir, ".rag")
    if reindex and os.path.isdir(rag_dir):
        close_chroma_client(project_dir)
        for attempt in range(3):
            try:
                shutil.rmtree(rag_dir)
                break
            except PermissionError:
                time.sleep(0.5 * (attempt + 1))

    client = get_chroma_client(project_dir)
    collection = get_or_create_collection(client)

    meta = load_index_meta(project_dir) or {}
    indexed_files: dict[str, str] = meta.get("file_hashes", {})

    allowed_ext = set(file_extensions) if file_extensions else set(INDEXABLE_EXTENSIONS.keys())

    project_path = Path(project_dir)
    all_chunks: list[ChunkInfo] = []
    files_processed = 0
    files_skipped = 0

    for root, dirs, files in os.walk(project_dir):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]

        for fname in files:
            fpath = Path(root) / fname
            ext = fpath.suffix.lower()
            if ext not in allowed_ext:
                continue
            size_limit = MAX_PDF_FILE_SIZE if ext == ".pdf" else MAX_FILE_SIZE
            if fpath.stat().st_size > size_limit:
                files_skipped += 1
                continue

            rel = fpath.relative_to(project_path).as_posix()

            try:
                content = fpath.read_bytes()
            except (OSError, PermissionError):
                files_skipped += 1
                continue
            file_hash = hashlib.sha256(content).hexdigest()[:16]

            if not reindex and rel in indexed_files and indexed_files[rel] == file_hash:
                files_skipped += 1
                continue

            chunks = chunk_file(fpath, project_path)
            if chunks:
                all_chunks.extend(chunks)
                indexed_files[rel] = file_hash
                files_processed += 1

    if not all_chunks:
        save_index_meta(project_dir, {
            **meta,
            "file_hashes": indexed_files,
            "last_updated": datetime.now(timezone.utc).isoformat(),
        })
        existing_count = collection.count()
        return (
            f"No new files to index. {files_skipped} files unchanged/skipped.\n"
            f"Existing index has {existing_count} chunks."
        )

    texts = [c.text for c in all_chunks]
    embeddings = embed_batch(texts)

    ids = [chunk_id(c.file_path, c.start_line, c.end_line) for c in all_chunks]
    metadatas = [
        {
            "file_path": c.file_path,
            "start_line": c.start_line,
            "end_line": c.end_line,
            "chunk_type": c.chunk_type,
            "name": c.name,
            "language": c.language,
        }
        for c in all_chunks
    ]

    batch_size = 100
    for i in range(0, len(ids), batch_size):
        collection.upsert(
            ids=ids[i : i + batch_size],
            embeddings=embeddings[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
            documents=texts[i : i + batch_size],
        )

    type_counts: dict[str, int] = {}
    for c in all_chunks:
        type_counts[c.language] = type_counts.get(c.language, 0) + 1

    save_index_meta(project_dir, {
        "file_hashes": indexed_files,
        "total_chunks": collection.count(),
        "total_files": len(indexed_files),
        "last_updated": datetime.now(timezone.utc).isoformat(),
        "embed_model": resolve_model("embed"),
        "type_breakdown": type_counts,
    })

    breakdown = ", ".join(f"{lang}: {cnt}" for lang, cnt in sorted(type_counts.items()))
    return (
        f"Indexed {files_processed} files -> {len(all_chunks)} new chunks.\n"
        f"Total chunks in index: {collection.count()}\n"
        f"Files skipped/unchanged: {files_skipped}\n"
        f"Chunk breakdown: {breakdown}\n"
        f"Storage: {project_dir}/.rag/"
    )


# ===================================================================
# rag_query — Query the indexed project
# ===================================================================

@mcp.tool()
def rag_query(
    project_dir: str,
    query: str,
    top_k: int = 5,
    context_only: bool = False,
    model: str = "",
) -> str:
    """Query an indexed project using natural language. Retrieves relevant code chunks and optionally generates an answer.

    Args:
        project_dir: Absolute path to the indexed project directory.
        query: Natural language question about the codebase.
        top_k: Number of chunks to retrieve (default 5).
        context_only: If True, return raw chunks without LLM answer generation.
        model: Optional model override for answer generation.
    """
    project_dir = os.path.abspath(project_dir)
    meta = load_index_meta(project_dir)
    if meta is None:
        return f"Error: No RAG index found at '{project_dir}'. Run rag_index first."

    client = get_chroma_client(project_dir)
    try:
        collection = client.get_collection(name=RAG_COLLECTION_NAME)
    except Exception:
        return "Error: RAG collection not found. Run rag_index first."

    if collection.count() == 0:
        return "Index is empty. Run rag_index to populate it."

    embed_model = resolve_model("embed")
    ensure_model_loaded(embed_model)
    query_response = ollama.embed(model=embed_model, input=query)
    query_embedding = query_response.embeddings[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    if not results["documents"] or not results["documents"][0]:
        return "No relevant chunks found for your query."

    chunks_text = []
    for i, (doc, meta_item, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ), 1):
        similarity = 1 - dist
        header = (
            f"### Chunk {i} -- {meta_item['file_path']}:"
            f"{meta_item['start_line']}-{meta_item['end_line']}"
            f" ({meta_item['chunk_type']}"
            f"{': ' + meta_item['name'] if meta_item.get('name') else ''})"
            f" [similarity: {similarity:.3f}]"
        )
        chunks_text.append(f"{header}\n```{meta_item.get('language', '')}\n{doc}\n```")

    context_block = "\n\n".join(chunks_text)

    if context_only:
        return f"**Query:** {query}\n**Retrieved {len(chunks_text)} chunks:**\n\n{context_block}"

    answer_model = resolve_model("code", model)
    ensure_model_loaded(answer_model)

    system_prompt = (
        "You are a code expert answering questions about a codebase. "
        "Use ONLY the provided code context to answer. "
        "Reference specific files and line numbers. "
        "If the context doesn't contain enough information, say so."
    )
    user_prompt = (
        f"Question: {query}\n\n"
        f"Code context from the project:\n\n{context_block}"
    )

    response = ollama.chat(
        model=answer_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    answer = response.message.content.strip()
    return (
        f"{answer}\n\n"
        f"---\n"
        f"_Sources: {', '.join(m['file_path'] + ':' + str(m['start_line']) for m in results['metadatas'][0])}_\n\n"
        f"---\n_[Answer model: {answer_model} | Embed model: {embed_model} | "
        f"{len(chunks_text)} chunks retrieved]_"
    )


# ===================================================================
# rag_status — Show index status and stats
# ===================================================================

@mcp.tool()
def rag_status(project_dir: str) -> str:
    """Show RAG index status: chunk count, files indexed, last updated, disk usage, and file type breakdown.

    Args:
        project_dir: Absolute path to the project directory.
    """
    project_dir = os.path.abspath(project_dir)
    meta = load_index_meta(project_dir)
    if meta is None:
        return f"No RAG index found at '{project_dir}'. Run rag_index to create one."

    rag_dir = os.path.join(project_dir, ".rag")

    total_size = 0
    for dirpath, dirnames, filenames in os.walk(rag_dir):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            try:
                total_size += os.path.getsize(fp)
            except OSError:
                pass

    if total_size < 1024:
        size_str = f"{total_size} B"
    elif total_size < 1024 * 1024:
        size_str = f"{total_size / 1024:.1f} KB"
    else:
        size_str = f"{total_size / (1024 * 1024):.1f} MB"

    try:
        client = get_chroma_client(project_dir)
        collection = client.get_collection(name=RAG_COLLECTION_NAME)
        chunk_count = collection.count()
    except Exception:
        chunk_count = meta.get("total_chunks", "unknown")

    breakdown = meta.get("type_breakdown", {})
    breakdown_str = "\n".join(
        f"  - {lang}: {cnt} chunks" for lang, cnt in sorted(breakdown.items())
    ) if breakdown else "  (none)"

    return (
        f"**RAG Index Status for** `{project_dir}`\n\n"
        f"- **Total chunks:** {chunk_count}\n"
        f"- **Files indexed:** {meta.get('total_files', 'unknown')}\n"
        f"- **Last updated:** {meta.get('last_updated', 'unknown')}\n"
        f"- **Embed model:** {meta.get('embed_model', 'unknown')}\n"
        f"- **Disk usage:** {size_str}\n"
        f"- **Storage path:** {rag_dir}\n\n"
        f"**File type breakdown:**\n{breakdown_str}"
    )


# ===================================================================
# rag_forget — Delete RAG index
# ===================================================================

@mcp.tool()
def rag_forget(project_dir: str) -> str:
    """Delete the RAG index (.rag/ directory) for a project entirely.

    Args:
        project_dir: Absolute path to the project directory.
    """
    project_dir = os.path.abspath(project_dir)
    rag_dir = os.path.join(project_dir, ".rag")

    if not os.path.isdir(rag_dir):
        return f"No RAG index found at '{project_dir}'. Nothing to delete."

    close_chroma_client(project_dir)

    total_size = 0
    for dirpath, dirnames, filenames in os.walk(rag_dir):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            try:
                total_size += os.path.getsize(fp)
            except OSError:
                pass

    last_err = None
    for attempt in range(3):
        try:
            shutil.rmtree(rag_dir)
            last_err = None
            break
        except PermissionError as e:
            last_err = e
            time.sleep(0.5 * (attempt + 1))
    if last_err:
        return f"Warning: Could not fully delete '{rag_dir}': {last_err}. Some files may remain."

    if total_size < 1024:
        size_str = f"{total_size} B"
    elif total_size < 1024 * 1024:
        size_str = f"{total_size / 1024:.1f} KB"
    else:
        size_str = f"{total_size / (1024 * 1024):.1f} MB"

    return f"Deleted RAG index for '{project_dir}'. Freed {size_str}."
