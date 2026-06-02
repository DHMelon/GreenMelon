"""Symbols: fast "name -> file:line" lookup across the workspace."""

import asyncio
import hashlib
import time
from pathlib import Path

from . import _lang_regex
from .cache import WorkspaceCache

# ==== Constants ====
MAX_RESULTS = 30
INDEX_KINDS = (
    "class",
    "function",
    "method",
    "export",
    "struct",
    "enum",
    "trait",
    "type",
    "module",
)
SUMMARY_EXTS = _lang_regex.CODE_EXTS + (".md", ".markdown", ".toml")
MAX_FILE_SIZE_FOR_SUMMARY = 200_000


# ==== Symbol index ====
def _hash_file(p: Path) -> str:
    try:
        return hashlib.sha1(p.read_bytes()).hexdigest()
    except OSError:
        return ""


def build_symbol_index(
    root: Path,
    files: list[Path],
    cache: WorkspaceCache,
    progress_cb=None,
) -> dict:
    prev = cache.get_symbols()
    prev_by_name: dict = prev.get("by_name", {}) or {}
    prev_file_sha: dict = prev.get("file_sha", {}) or {}

    code_files = [p for p in files if p.suffix.lower() in _lang_regex.CODE_EXTS]
    total = len(code_files)

    new_file_sha: dict[str, str] = {}
    to_scan: list[tuple[Path, str, str]] = []
    for i, p in enumerate(code_files):
        try:
            rel = p.relative_to(root).as_posix()
        except ValueError:
            continue
        sha = _hash_file(p)
        if not sha:
            continue
        new_file_sha[rel] = sha
        if prev_file_sha.get(rel) != sha:
            to_scan.append((p, rel, sha))
        if progress_cb:
            progress_cb("Scanning files", i + 1, total)

    # Carry forward symbols from unchanged files
    unchanged = {
        rel for rel, sha in new_file_sha.items() if prev_file_sha.get(rel) == sha
    }
    by_name: dict[str, list[dict]] = {}
    for name, entries in prev_by_name.items():
        kept = [
            e for e in entries if isinstance(e, dict) and e.get("file") in unchanged
        ]
        if kept:
            by_name[name] = kept

    # Re-scan changed/new files
    for i, (p, rel, _sha) in enumerate(to_scan):
        try:
            content = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        info = _lang_regex.extract_for_path(rel, content)
        for entry in info.symbols:
            name, line, kind = entry[0], entry[1], entry[2]
            parent = entry[3] if len(entry) > 3 else None
            rec: dict = {"file": rel, "line": line, "kind": kind}
            if parent:
                rec["parent"] = parent
            by_name.setdefault(name, []).append(rec)
        if progress_cb:
            progress_cb("Building Symbol Index", i + 1, max(1, len(to_scan)))

    cache.put_symbols(by_name, new_file_sha)
    return {"by_name": by_name, "file_sha": new_file_sha}


# ==== File summaries ====
def build_file_summaries(
    root: Path,
    files: list[Path],
    cache: WorkspaceCache,
    progress_cb=None,
    *,
    client=None,
    loop: asyncio.AbstractEventLoop | None = None,
    llm_budget: int = 8,
    llm_wall_clock_sec: float = 30.0,
) -> dict[str, str]:
    from .summarize import _hash, _llm_summary, heuristic_summary
    from .summarize import LLM_LARGE_FILE_THRESHOLD

    candidates = [p for p in files if p.suffix.lower() in SUMMARY_EXTS]

    def _size(p: Path) -> int:
        try:
            return p.stat().st_size
        except OSError:
            return 0

    candidates.sort(key=_size, reverse=True)
    total = len(candidates)
    out: dict[str, str] = {}
    llm_used = 0
    llm_start = time.monotonic()
    can_llm = client is not None and loop is not None

    for i, p in enumerate(candidates):
        try:
            rel = p.relative_to(root).as_posix()
        except ValueError:
            continue
        try:
            stat = p.stat()
            if stat.st_size > MAX_FILE_SIZE_FOR_SUMMARY:
                continue
            content = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        sha = _hash(content)
        existing = cache.get_summary(rel, sha)
        if existing:
            out[rel] = existing
            if progress_cb:
                progress_cb("Summarizing files", i + 1, total)
            continue

        summary = heuristic_summary(rel, content)
        wall_left = llm_wall_clock_sec - (time.monotonic() - llm_start)
        if (
            can_llm
            and llm_used < llm_budget
            and wall_left > 1.0
            and len(content) > LLM_LARGE_FILE_THRESHOLD
        ):
            try:
                future = asyncio.run_coroutine_threadsafe(
                    _llm_summary(rel, content, client), loop
                )
                llm = future.result(timeout=wall_left)
            except Exception:
                llm = None
            if llm:
                summary = f"{summary}\n\nSummary:\n{llm}"
                llm_used += 1
        cache.put_summary(rel, sha, summary)
        out[rel] = summary
        if progress_cb:
            progress_cb("Summarizing files", i + 1, total)
    return out


# ==== Lookup ====
def lookup(index: dict | None, name: str, kind: str = "any") -> list[dict]:
    if not index or not isinstance(index, dict):
        return []
    by_name = index.get("by_name") or {}
    if not name:
        return []
    parent_filter: str | None = None
    if "." in name:
        prefix = "~" if name.startswith("~") else ""
        bare = name[1:] if prefix else name
        if "." in bare:
            head, tail = bare.split(".", 1)
            if head and tail:
                parent_filter = head
                name = prefix + tail

    def _accepts(e: dict) -> bool:
        if kind != "any" and e.get("kind") != kind:
            return False
        if parent_filter and e.get("parent") != parent_filter:
            return False
        return True

    out: list[dict] = []
    if name.startswith("~"):
        needle = name[1:].lower()
        if not needle:
            return []
        for k, entries in by_name.items():
            if needle in k.lower():
                for e in entries:
                    if _accepts(e):
                        out.append({"name": k, **e})
    else:
        for e in by_name.get(name, []):
            if _accepts(e):
                out.append({"name": name, **e})
    out.sort(key=lambda r: (r.get("file", ""), r.get("line", 0)))
    return out


# ==== Directory summaries ====
_PROMINENT_KINDS = (
    "class",
    "struct",
    "trait",
    "module",
    "enum",
    "type",
    "function",
    "export",
)


def build_dir_summaries(
    root: Path,
    files: list[Path],
    cache: WorkspaceCache,
    progress_cb=None,
) -> dict[str, str]:

    by_dir: dict[str, list[Path]] = {}
    for p in files:
        if p.suffix.lower() not in _lang_regex.CODE_EXTS:
            continue
        try:
            rel = p.relative_to(root)
        except ValueError:
            continue
        d = rel.parent.as_posix()
        if d == ".":
            continue
        by_dir.setdefault(d, []).append(p)

    out: dict[str, str] = {}
    dirs = sorted(by_dir.keys())
    for i, d in enumerate(dirs):
        paths = by_dir[d]
        prominent: list[str] = []
        seen: set[str] = set()
        for p in paths[:25]:
            try:
                content = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            info = _lang_regex.extract_for_path(p.name, content)
            for entry in info.symbols:
                name, kind = entry[0], entry[2]
                if kind not in _PROMINENT_KINDS:
                    continue
                if name in seen:
                    continue
                seen.add(name)
                prominent.append(name)
                if len(prominent) >= 8:
                    break
            if len(prominent) >= 8:
                break
        if not prominent:
            prominent = [p.stem for p in paths[:5]]
        n_files = len(paths)
        head = ", ".join(prominent[:6])
        extra = len(prominent) - 6
        if extra > 0:
            head += f" (+{extra})"
        out[d] = f"{n_files} files: {head}" if n_files > 1 else head
        if progress_cb:
            progress_cb("Summarizing directories", i + 1, len(dirs))

    cache.put_dir_summaries(out)
    return out


# ==== Result formatting ====
def format_results(results: list[dict]) -> str:
    if not results:
        return (
            "(no symbols match — try ~prefix for substring search, or check spelling)"
        )
    lines: list[str] = []
    for r in results[:MAX_RESULTS]:
        name = r.get("name", "?")
        parent = r.get("parent")
        display = f"{parent}.{name}" if parent else name
        lines.append(
            f"{display:<32}  {r.get('kind','?'):<8}  "
            f"{r.get('file','?')}:{r.get('line','?')}"
        )
    if len(results) > MAX_RESULTS:
        lines.append(f"… (+{len(results) - MAX_RESULTS} more — narrow with kind=)")
    return "\n".join(lines)
