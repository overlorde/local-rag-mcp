"""
Ollama MCP Server — Entry point.

Provides 16 tools for local LLM inference, code analysis, embeddings,
semantic search, structured extraction, and RAG over codebases.
All processing runs locally via Ollama. Zero cost, zero data leakage.
"""

from app import mcp

# Import tool modules to register them on the mcp instance via decorators
import tools       # noqa: F401 — 12 core tools
import tools_rag   # noqa: F401 — 4 RAG tools

if __name__ == "__main__":
    mcp.run()
