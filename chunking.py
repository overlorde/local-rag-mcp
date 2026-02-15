"""
Code and document chunking for the RAG pipeline.

Supports:
- Python: AST-based extraction of functions and classes
- C/C++: Regex + brace-balancing for functions, structs, enums
- PDF: Page-grouped text extraction via PyMuPDF
- Generic: Fixed-size line chunks with overlap (fallback)
"""

import ast
import re
from dataclasses import dataclass
from pathlib import Path

import fitz as pymupdf

from config import INDEXABLE_EXTENSIONS


@dataclass
class ChunkInfo:
    text: str
    file_path: str          # relative to project root
    start_line: int
    end_line: int
    chunk_type: str         # function, class, struct, text_block, pdf_pages
    name: str               # function/class name or ""
    language: str


# ---------------------------------------------------------------------------
# Python chunker — AST-based
# ---------------------------------------------------------------------------

def chunk_python(source: str, rel_path: str) -> list[ChunkInfo]:
    """Extract functions and classes from Python source using AST."""
    chunks: list[ChunkInfo] = []
    lines = source.splitlines(keepends=True)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return chunk_generic(source, rel_path, "python")

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = node.lineno
            end = node.end_lineno or start
            text = "".join(lines[start - 1 : end])
            chunks.append(ChunkInfo(
                text=text, file_path=rel_path, start_line=start, end_line=end,
                chunk_type="function", name=node.name, language="python",
            ))
        elif isinstance(node, ast.ClassDef):
            start = node.lineno
            end = node.end_lineno or start
            text = "".join(lines[start - 1 : end])
            chunks.append(ChunkInfo(
                text=text, file_path=rel_path, start_line=start, end_line=end,
                chunk_type="class", name=node.name, language="python",
            ))

    if not chunks:
        return chunk_generic(source, rel_path, "python")
    return chunks


# ---------------------------------------------------------------------------
# C/C++ chunker — Regex + brace matching
# ---------------------------------------------------------------------------

_C_FUNC_RE = re.compile(
    r'^[ \t]*'
    r'(?:(?:static|inline|extern|const|unsigned|signed|volatile|struct|enum)\s+)*'
    r'[\w*&:<>, \t]+'
    r'\s+(\w+)\s*\([^)]*\)\s*\{',
    re.MULTILINE,
)

_C_STRUCT_RE = re.compile(
    r'^[ \t]*(?:typedef\s+)?(?:struct|enum|union)\s+(\w*)\s*\{',
    re.MULTILINE,
)


def _find_matching_brace(source: str, open_pos: int) -> int:
    """Find the position of the closing brace matching the one at open_pos."""
    depth = 0
    i = open_pos
    in_string = False
    string_char = ""
    in_line_comment = False
    in_block_comment = False

    while i < len(source):
        ch = source[i]

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
        elif in_block_comment:
            if ch == "*" and i + 1 < len(source) and source[i + 1] == "/":
                in_block_comment = False
                i += 1
        elif in_string:
            if ch == "\\" and i + 1 < len(source):
                i += 1
            elif ch == string_char:
                in_string = False
        else:
            if ch == "/" and i + 1 < len(source):
                if source[i + 1] == "/":
                    in_line_comment = True
                    i += 1
                elif source[i + 1] == "*":
                    in_block_comment = True
                    i += 1
            elif ch in ('"', "'"):
                in_string = True
                string_char = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return -1


def chunk_c_cpp(source: str, rel_path: str, language: str) -> list[ChunkInfo]:
    """Extract functions and structs from C/C++ source using regex + brace matching."""
    chunks: list[ChunkInfo] = []
    lines = source.splitlines(keepends=True)

    line_starts = [0]
    for line in lines:
        line_starts.append(line_starts[-1] + len(line))

    def _offset_to_line(offset: int) -> int:
        for i, start in enumerate(line_starts):
            if start > offset:
                return i
        return len(lines)

    seen_ranges: set[tuple[int, int]] = set()

    for pattern, chunk_type in [(_C_FUNC_RE, "function"), (_C_STRUCT_RE, "struct")]:
        for m in pattern.finditer(source):
            brace_pos = source.index("{", m.start())
            end_pos = _find_matching_brace(source, brace_pos)
            if end_pos == -1:
                continue
            start_line = _offset_to_line(m.start())
            end_line = _offset_to_line(end_pos)
            key = (start_line, end_line)
            if key in seen_ranges:
                continue
            seen_ranges.add(key)
            text = "".join(lines[start_line - 1 : end_line])
            name = m.group(1) if m.group(1) else ""
            chunks.append(ChunkInfo(
                text=text, file_path=rel_path, start_line=start_line,
                end_line=end_line, chunk_type=chunk_type, name=name,
                language=language,
            ))

    if not chunks:
        return chunk_generic(source, rel_path, language)
    return chunks


# ---------------------------------------------------------------------------
# Generic chunker — fixed-size with overlap
# ---------------------------------------------------------------------------

def chunk_generic(source: str, rel_path: str, language: str,
                  chunk_size: int = 50, overlap: int = 10) -> list[ChunkInfo]:
    """Fixed-size line chunks with overlap. Fallback for any language."""
    lines = source.splitlines(keepends=True)
    chunks: list[ChunkInfo] = []
    i = 0
    while i < len(lines):
        end = min(i + chunk_size, len(lines))
        text = "".join(lines[i:end])
        if text.strip():
            chunks.append(ChunkInfo(
                text=text, file_path=rel_path, start_line=i + 1,
                end_line=end, chunk_type="text_block", name="",
                language=language,
            ))
        i += chunk_size - overlap
    return chunks


# ---------------------------------------------------------------------------
# PDF chunker — page-grouped text extraction
# ---------------------------------------------------------------------------

def chunk_pdf(file_path: Path, rel_path: str) -> list[ChunkInfo]:
    """Extract text from PDF pages and chunk by page groups."""
    chunks: list[ChunkInfo] = []
    try:
        doc = pymupdf.open(str(file_path))
    except Exception:
        return []

    pages: list[tuple[int, str]] = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        if text.strip():
            pages.append((page_num + 1, text))
    doc.close()

    if not pages:
        return []

    group_size = 3
    overlap = 1
    i = 0
    while i < len(pages):
        group = pages[i : i + group_size]
        combined_text = "\n\n".join(
            f"[Page {pn}]\n{text}" for pn, text in group
        )
        start_page = group[0][0]
        end_page = group[-1][0]
        chunks.append(ChunkInfo(
            text=combined_text,
            file_path=rel_path,
            start_line=start_page,
            end_line=end_page,
            chunk_type="pdf_pages",
            name=f"pages {start_page}-{end_page}",
            language="pdf",
        ))
        i += group_size - overlap

    return chunks


# ---------------------------------------------------------------------------
# Dispatcher — picks the right chunker by file extension
# ---------------------------------------------------------------------------

def chunk_file(file_path: Path, project_dir: Path) -> list[ChunkInfo]:
    """Read a file and dispatch to the appropriate chunker."""
    rel = file_path.relative_to(project_dir).as_posix()
    ext = file_path.suffix.lower()
    language = INDEXABLE_EXTENSIONS.get(ext, "text")

    if language == "pdf":
        return chunk_pdf(file_path, rel)

    try:
        source = file_path.read_text(encoding="utf-8", errors="replace")
    except (OSError, PermissionError):
        return []

    if not source.strip():
        return []

    if language == "python":
        return chunk_python(source, rel)
    elif language in ("c", "cpp", "c_header", "cpp_header"):
        return chunk_c_cpp(source, rel, language)
    else:
        return chunk_generic(source, rel, language)
