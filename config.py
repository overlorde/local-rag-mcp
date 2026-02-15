"""
Configuration constants for the Ollama MCP Server.
Model routing, file extension mappings, and RAG pipeline settings.
"""

# ---------------------------------------------------------------------------
# Model routing — maps task context types to the best local model
# ---------------------------------------------------------------------------

MODEL_ROUTES: dict[str, str] = {
    "code": "qwen2.5-coder:7b",
    "reasoning": "qwen3:8b",
    "general": "mistral:latest",
    "fast": "qwen3-nothink:latest",
    "summarize": "mistral-16k:latest",
    "embed": "mistral:latest",
    "lightweight": "gemma3:4b",
}

DEFAULT_MODEL = "mistral:latest"

# Capabilities metadata for ollama_list_models
MODEL_CAPABILITIES: dict[str, str] = {
    "mistral:latest": "General chat, embeddings",
    "qwen2.5-coder:7b": "Code tasks, fill-in-the-middle completion",
    "qwen3:8b": "Deep reasoning with thinking mode",
    "qwen3-nothink:latest": "Fast general tasks (no thinking overhead)",
    "gemma3:4b": "Lightweight/fast tasks",
    "mistral-16k:latest": "Long context summarization (16k context)",
}

# ---------------------------------------------------------------------------
# RAG pipeline constants
# ---------------------------------------------------------------------------

INDEXABLE_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".c": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".h": "c_header",
    ".hpp": "cpp_header",
    ".hxx": "cpp_header",
    ".js": "javascript",
    ".ts": "typescript",
    ".jsx": "javascript",
    ".tsx": "typescript",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
    ".lua": "lua",
    ".sh": "shell",
    ".bash": "shell",
    ".md": "markdown",
    ".txt": "text",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".cfg": "config",
    ".ini": "config",
    ".xml": "xml",
    ".html": "html",
    ".css": "css",
    ".sql": "sql",
    ".pdf": "pdf",
    ".r": "r",
    ".R": "r",
    ".swift": "swift",
    ".kt": "kotlin",
    ".cs": "csharp",
    ".php": "php",
    ".pl": "perl",
    ".zig": "zig",
    ".asm": "assembly",
    ".s": "assembly",
    ".S": "assembly",
    ".cmake": "cmake",
    ".makefile": "make",
    ".mk": "make",
}

SKIP_DIRS: set[str] = {
    ".git", "__pycache__", "node_modules", "build", "dist", ".rag",
    ".venv", "venv", "env", ".env", ".tox", ".mypy_cache", ".pytest_cache",
    ".eggs", "*.egg-info", "target", "out", "bin", "obj", ".idea", ".vscode",
    ".vs", "Debug", "Release", "x64", "x86", ".cache",
}

MAX_FILE_SIZE = 512 * 1024              # 512 KB for text/code files
MAX_PDF_FILE_SIZE = 50 * 1024 * 1024    # 50 MB for PDFs
EMBED_BATCH_SIZE = 20
RAG_COLLECTION_NAME = "rag_chunks"
