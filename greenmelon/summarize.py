"""Summarize: short structural blurbs of individual files for the agent."""

import hashlib
import re

from . import _lang_regex

# ==== Constants ====
MAX_SUMMARY_CHARS = 1500
LLM_FALLBACK_SIZE_THRESHOLD = 6_000
LLM_FALLBACK_USEFUL_MIN = 80
LLM_SUMMARY_NUM_PREDICT = 384
LLM_LARGE_FILE_THRESHOLD = 15_000

CODE_EXTS = _lang_regex.CODE_EXTS
MARKDOWN_EXTS = (".md", ".markdown")
DATA_EXTS = (".toml", ".json", ".yaml", ".yml", ".cfg", ".ini")

_TRUNCATION_NOTE = re.compile(r"\n*\[truncated:[^\]]*\]\s*$")

_READ_ERROR_PREFIXES = (
    "File does not exist:",
    "Path is a directory",
    "(offset ",
    "Denied by user.",
    "[elided",
    "[summary of",
)

_SUMMARY_SYSTEM_PROMPT = (
    "You write a 3-5 line summary of a source file so an assistant can decide "
    "later whether to re-read it. Mention purpose, key symbols (functions, "
    "classes, exports), and any notable data. Reply with the summary only,"
    "no preamble, no markdown headers."
)


# ==== Helpers ====
def _ext(path: str) -> str:
    name = path.rsplit("/", 1)[-1]
    if "." not in name:
        return ""
    return "." + name.rsplit(".", 1)[-1].lower()


def _hash(content: str) -> str:
    return hashlib.sha1(content.encode("utf-8", errors="replace")).hexdigest()


def strip_truncation_note(content: str) -> str:
    return _TRUNCATION_NOTE.sub("", content).rstrip()


def is_read_error(content: str) -> bool:
    c = content.lstrip()
    return any(c.startswith(p) for p in _READ_ERROR_PREFIXES)


def _cap(s: str, n: int = MAX_SUMMARY_CHARS) -> str:
    s = s.strip()
    if len(s) <= n:
        return s
    return s[: n - 1].rstrip() + "…"


def _adaptive_cap(n_symbols: int) -> int:
    return min(MAX_SUMMARY_CHARS, max(400, 80 + n_symbols * 35))


# ==== Outline building ====
def _extract_python_docstring(content: str) -> str | None:
    lines = content.splitlines()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if not s or s.startswith("#!") or s.startswith("# -*-"):
            i += 1
            continue
        if s.startswith(('"""', "'''")):
            quote = s[:3]
            rest = s[3:]
            if quote in rest:
                return rest.split(quote, 1)[0].strip() or None
            body: list[str] = [rest] if rest else []
            for j in range(i + 1, min(i + 30, len(lines))):
                line = lines[j]
                if quote in line:
                    body.append(line.split(quote, 1)[0])
                    break
                body.append(line)
            text = "\n".join(b for b in body if b is not None).strip()
            return text or None
        return None
    return None


def _entries_of_kind(
    info: _lang_regex.LangInfo, kind: str
) -> list[tuple[str, int, str | None]]:
    out: list[tuple[str, int, str | None]] = []
    for s in info.symbols:
        if s[2] != kind:
            continue
        parent = s[3] if len(s) > 3 else None
        out.append((s[0], s[1], parent))
    return out


def _format_section(
    label: str, items: list[tuple[str, int, str | None]], cap: int
) -> str | None:
    if not items:
        return None
    items = sorted(items, key=lambda x: x[1])
    head = ", ".join(f"{n} (l.{ln})" for n, ln, _ in items[:cap])
    extra = len(items) - cap
    if extra > 0:
        head += f" (+{extra})"
    return f"{label}: {head}"


def _python_outline(content: str, *, full: bool = False) -> str:
    info = _lang_regex.extract_python(content)
    classes = _entries_of_kind(info, "class")
    methods = _entries_of_kind(info, "method")
    funcs = _entries_of_kind(info, "function")

    methods_by_parent: dict[str, list[tuple[str, int]]] = {}
    for name, line, parent in methods:
        if not parent:
            continue
        methods_by_parent.setdefault(parent, []).append((name, line))

    parts: list[str] = []
    doc = _extract_python_docstring(content)
    if doc:
        parts.append(_cap(doc, 200))

    method_cap = 999 if full else 14
    func_cap = 999 if full else 12

    if classes:
        cls_lines: list[str] = ["classes:"]
        for name, line, _parent in classes:
            members = methods_by_parent.get(name, [])
            members.sort(key=lambda m: m[1])
            head = [f"{m_name} (l.{m_line})" for m_name, m_line in members[:method_cap]]
            extra = len(members) - method_cap
            head_str = ", ".join(head) + (f" (+{extra} more)" if extra > 0 else "")
            cls_lines.append(
                f"  {name} (l.{line}): {head_str}"
                if head_str
                else f"  {name} (l.{line})"
            )
        parts.append("\n".join(cls_lines))

    funcs_section = _format_section("functions", funcs, func_cap)
    if funcs_section:
        parts.append(funcs_section)

    if info.imports:
        parts.append(f"imports: {info.imports}")

    return "\n".join(parts)


# ==== Language summaries ====
_LANG_SUMMARIES: dict[str, tuple] = {
    ".ts": (
        _lang_regex.extract_ts,
        [("classes", "class", 8), ("functions", "function", 10)],
    ),
    ".rs": (
        _lang_regex.extract_rust,
        [
            ("structs", "struct", 8),
            ("enums", "enum", 8),
            ("traits", "trait", 8),
            ("fns", "function", 14),
        ],
    ),
    ".go": (
        _lang_regex.extract_go,
        [("types", "type", 10), ("funcs", "function", 14)],
    ),
    ".rb": (
        _lang_regex.extract_ruby,
        [
            ("modules", "module", 8),
            ("classes", "class", 8),
            ("defs", "function", 14),
        ],
    ),
}
for _alias in (".tsx", ".js", ".jsx"):
    _LANG_SUMMARIES[_alias] = _LANG_SUMMARIES[".ts"]


def _generic_summary(
    content: str, extractor, sections: list[tuple[str, str, int]]
) -> str:
    info = extractor(content)
    parts: list[str] = []
    if info.package:
        parts.append(f"package {info.package}")
    if info.exports:
        head = ", ".join(info.exports[:12])
        if len(info.exports) > 12:
            head += f" (+{len(info.exports) - 12})"
        parts.append(f"exports: {head}")
    for label, kind, cap in sections:
        section = _format_section(label, _entries_of_kind(info, kind), cap)
        if section:
            parts.append(section)
    if info.imports:
        parts.append(f"imports: {info.imports}")
    return "\n".join(parts)


# ==== Markdown, data, fallback ====
def _markdown_summary(content: str) -> str:
    headings = re.findall(r"^(#{1,3})\s+(.+?)\s*$", content, re.M)
    parts: list[str] = []
    if headings:
        labels = [f"{'#' * len(h)} {t}" for h, t in headings[:6]]
        parts.append("headings: " + " · ".join(labels))
    for line in content.splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            parts.append(_cap(s, 200))
            break
    return "\n".join(parts)


def _data_summary(content: str) -> str:
    keys: list[str] = []
    for line in content.splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "//")):
            continue
        m = re.match(r"^\[([^\]]+)\]\s*$", s)
        if m:
            keys.append(f"[{m.group(1)}]")
            continue
        m = re.match(r"^([A-Za-z_][\w-]*)\s*[:=]", s)
        if m:
            keys.append(m.group(1))
        if len(keys) >= 12:
            keys.append("…")
            break
    return "top-level keys: " + ", ".join(keys) if keys else ""


def _fallback_summary(content: str) -> str:
    for line in content.splitlines():
        s = line.strip()
        if s:
            return _cap(s, 200)
    return ""


# ==== Public outlines ====
def _summary_body(path: str, content: str) -> str:
    ext = _ext(path)
    if ext == ".py":
        return _python_outline(content)
    if ext in _LANG_SUMMARIES:
        extractor, sections = _LANG_SUMMARIES[ext]
        return _generic_summary(content, extractor, sections)
    if ext in MARKDOWN_EXTS:
        return _markdown_summary(content)
    if ext in DATA_EXTS:
        return _data_summary(content)
    return _fallback_summary(content)


def full_outline(path: str, content: str) -> str:
    ext = _ext(path)
    body = (
        _python_outline(content, full=True)
        if ext == ".py"
        else _summary_body(path, content)
    )
    body = body.strip() or _fallback_summary(content)
    return f"{body}\n({len(content)} chars)" if body else f"({len(content)} chars)"


def heuristic_summary(path: str, content: str) -> str:
    ext = _ext(path)
    body = _summary_body(path, content).strip() or _fallback_summary(content)
    n_symbols = 0
    if ext in CODE_EXTS:
        n_symbols = sum(1 for _ in _lang_regex.extract_for_path(path, content).symbols)
    size_line = f"({len(content)} chars)"
    combined = (body + "\n" + size_line).strip() if body else size_line
    return _cap(combined, _adaptive_cap(n_symbols))


_STRUCTURAL_RE = re.compile(
    r"^(classes|defs|funcs|functions|exports|structs|enums|traits|types|"
    r"modules|headings|top-level keys|package|imports):",
    re.M,
)


def _heuristic_is_useful(summary: str, content: str) -> bool:
    s = summary.strip()
    if len(content) > LLM_LARGE_FILE_THRESHOLD:
        return False
    if _STRUCTURAL_RE.search(s):
        return True
    if len(content) > LLM_FALLBACK_SIZE_THRESHOLD:
        return False
    return len(s) >= LLM_FALLBACK_USEFUL_MIN


# ==== LLM summary ====
async def _llm_summary(path: str, content: str, client) -> str | None:
    try:
        snippet = content if len(content) <= 12_000 else content[:12_000] + "\n…"
        resp = await client.chat(
            messages=[
                {"role": "system", "content": _SUMMARY_SYSTEM_PROMPT},
                {"role": "user", "content": f"Path: {path}\n\n{snippet}"},
            ],
            tools=None,
            options_override={"num_predict": LLM_SUMMARY_NUM_PREDICT},
        )
    except Exception:
        return None
    msg = (resp.get("message") or {}).get("content") or ""
    msg = msg.strip()
    return _cap(msg, MAX_SUMMARY_CHARS) if msg else None


# ==== Main entry ====
async def summarize_file_content(
    path: str,
    content: str,
    *,
    client=None,
    cache: dict[tuple[str, str], str] | None = None,
    workspace_cache=None,
) -> str:
    content = strip_truncation_note(content)
    sha = _hash(content)
    key = (path, sha)
    if cache is not None and key in cache:
        return cache[key]

    if workspace_cache is not None:
        disk = workspace_cache.get_summary(path, sha)
        if disk:
            if cache is not None:
                cache[key] = disk
            return disk

    heur = heuristic_summary(path, content)
    summary = heur
    if client is not None and not _heuristic_is_useful(heur, content):
        llm = await _llm_summary(path, content, client)
        if llm:
            summary = f"{heur}\n\nSummary:\n{llm}"

    if cache is not None:
        cache[key] = summary
    if workspace_cache is not None:
        workspace_cache.put_summary(path, sha, summary)
    return summary
