"""Tools: every tool implementation the agent can call."""

import difflib
import hashlib
import re
import subprocess
from pathlib import Path

from . import symbols as _symbols_mod
from .workspace_map import build_workspace_map

# ==== Constants and aliases ====
MAX_READ_BYTES = 16_384
SMALL_FILE_THRESHOLD = 32_768
MAX_RG_OUTPUT = 6_000
MAX_LS_ENTRIES = 80
MAX_SHELL_OUTPUT = 6_000
MAX_SYMBOL_BODY_BYTES = 12_288

_LEGACY_NAME_ALIASES: dict[str, str] = {
    "read_file": "read",
    "list_dir": "ls",
    "write_file": "write",
    "create_file": "write",
    "new_file": "write",
    "file_create": "write",
    "str_replace_editor": "write",
    "edit_file": "edit",
    "run_shell": "shell",
}

_LEGACY_ARG_ALIASES: dict[str, dict[str, str]] = {
    "write": {"file_path": "path", "text": "content", "file_content": "content"},
    "edit": {"file_path": "path", "old_str": "find", "new_str": "replace"},
    "read": {"file_path": "path"},
}

_LEGACY_FS_OPS: dict[str, str] = {
    "delete_file": "delete",
    "move_file": "move",
    "make_dir": "mkdir",
}


_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")


# ==== Diff preview ====
def _diff_preview(
    old: str, new: str, path: str, is_new: bool
) -> list[tuple[str, str, int | None]]:
    if is_new:
        out: list[tuple[str, str, int | None]] = [("h", f"(new file) {path}", None)]
        for i, line in enumerate(new.splitlines(), 1):
            out.append(("+", line, i))
        return out
    diff = difflib.unified_diff(
        old.splitlines(),
        new.splitlines(),
        lineterm="",
        n=1,
        fromfile=f"a/{path}",
        tofile=f"b/{path}",
    )
    out: list[tuple[str, str, int | None]] = []
    old_no = new_no = 0
    context_collapsed = False
    first_hunk = True
    for raw in diff:
        if not raw or raw.startswith("---") or raw.startswith("+++"):
            continue
        if raw.startswith("@@"):
            m = _HUNK_RE.match(raw)
            if m:
                old_no = int(m.group(1))
                new_no = int(m.group(2))
                if not first_hunk:
                    out.append((" ", "…", None))
                first_hunk = False
                context_collapsed = False
            continue
        if raw.startswith("+"):
            out.append(("+", raw[1:], new_no))
            new_no += 1
            context_collapsed = False
        elif raw.startswith("-"):
            out.append(("-", raw[1:], old_no))
            old_no += 1
            context_collapsed = False
        elif raw.startswith(" "):
            if not context_collapsed:
                out.append((" ", raw[1:], new_no))
                context_collapsed = True
            else:
                if not out or out[-1] != (" ", "…", None):
                    out.append((" ", "…", None))
            old_no += 1
            new_no += 1
    if not out:
        out.append(("h", "(no changes)", None))
    return out


# ==== Path safety ====
def _safe_path(path: str, root: Path) -> Path:
    p = (root / path).resolve()
    if root not in p.parents and p != root:
        raise ValueError(f"Path escapes workspace root: {path} (Saving you a disaster)")
    return p


# ==== Read and view ====
def read_file(path: str, root: Path, offset: int = 0) -> str:
    p = _safe_path(path, root)
    if not p.exists():
        return f"File does not exist: {path}"
    if p.is_dir():
        return f"Path is a directory, not a file: {path} (use ls)"
    data = p.read_bytes()
    total = len(data)
    offset = max(0, int(offset))
    if offset >= total and total > 0:
        return f"(offset {offset} is past end of file; total size {total} bytes)"
    if offset == 0 and total <= SMALL_FILE_THRESHOLD:
        return data.decode("utf-8", errors="replace")
    end = min(total, offset + MAX_READ_BYTES)
    chunk = data[offset:end].decode("utf-8", errors="replace")
    if end < total:
        chunk += (
            f"\n\n[truncated: read {end - offset} of {total} bytes "
            f"starting at offset {offset}. "
            f"Call read again with offset={end} to continue. "
            "For navigation, prefer `outline` or `view_symbol`.]"
        )
    return chunk


def view_outline(path: str, root: Path, workspace_cache=None) -> str:
    from . import summarize as _summarize

    try:
        p = _safe_path(path, root)
    except ValueError as e:
        return str(e)
    if not p.exists():
        return f"File does not exist: {path}"
    if p.is_dir():
        return f"Path is a directory, not a file: {path} (use ls)"
    try:
        content = p.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return f"Read error: {type(e).__name__}: {e}"

    outline = _summarize.full_outline(path, content)
    if workspace_cache is not None:
        sha = hashlib.sha1(content.encode("utf-8", errors="replace")).hexdigest()
        cached = workspace_cache.get_summary(path, sha)
        if cached and not _summarize._STRUCTURAL_RE.search(cached):
            return f"{outline}\n\nSummary:\n{cached}"
    return outline


def view_symbol(
    name: str,
    root: Path,
    symbol_index: dict | None = None,
    path_hint: str | None = None,
) -> str:
    if not symbol_index:
        return (
            "Symbol index not yet built. Use `search` for now; the index "
            "becomes available after warmup completes."
        )
    results = _symbols_mod.lookup(symbol_index, name, "any")
    if path_hint:
        results = [r for r in results if r.get("file") == path_hint]
    if not results:
        return (
            f"(no symbol found matching '{name}' — try ~prefix for substring "
            "match, or check spelling)"
        )
    if len(results) > 1:
        return (
            f"(multiple symbols match '{name}'; pass path= to disambiguate, "
            "or call with 'Class.method' form)\n" + _symbols_mod.format_results(results)
        )

    r = results[0]
    file_rel = r.get("file", "")
    start_line = int(r.get("line", 1))
    parent = r.get("parent")
    kind = r.get("kind", "?")
    sym_name = r.get("name", name)

    try:
        p = _safe_path(file_rel, root)
    except ValueError as e:
        return str(e)
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as e:
        return f"Read error: {type(e).__name__}: {e}"

    if start_line < 1 or start_line > len(lines):
        return (
            f"(symbol index points to {file_rel}:{start_line} but file has "
            f"{len(lines)} lines — the index may be stale; try `read` instead)"
        )

    def_line = lines[start_line - 1]
    base_indent = len(def_line) - len(def_line.lstrip())

    end_excl = len(lines)
    for i in range(start_line, len(lines)):
        line = lines[i]
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        ind = len(line) - len(stripped)
        if ind <= base_indent:
            end_excl = i
            break

    body = "\n".join(lines[start_line - 1 : end_excl]).rstrip()
    if len(body) > MAX_SYMBOL_BODY_BYTES:
        body = (
            body[:MAX_SYMBOL_BODY_BYTES].rstrip()
            + "\n… [truncated at 12KB call `read` with offset to see more]"
        )
    display = f"{parent}.{sym_name}" if parent else sym_name
    header = f"# {file_rel}:{start_line}  {display}  ({kind})"
    return f"{header}\n{body}"


# ==== Listing and search ====
def list_dir(path: str, root: Path) -> str:
    p = _safe_path(path or ".", root)
    if not p.exists():
        return f"Directory does not exist: {path}"
    if not p.is_dir():
        return f"Not a directory: {path}"
    try:
        children = sorted(p.iterdir(), key=lambda c: (not c.is_dir(), c.name.lower()))
    except PermissionError:
        return f"Permission denied: {path}"
    entries: list[str] = []
    truncated = 0
    for child in children:
        if len(entries) >= MAX_LS_ENTRIES:
            truncated = len(children) - len(entries)
            break
        kind = "d" if child.is_dir() else "f"
        try:
            rel = child.relative_to(root)
        except ValueError:
            rel = child.name
        entries.append(f"{kind} {rel}")
    if truncated:
        entries.append(f"… (+{truncated} more narrow with a subdir)")
    return "\n".join(entries) or "(empty)"


def ripgrep(query: str, root: Path) -> str:
    try:
        out = subprocess.run(
            [
                "rg",
                "--line-number",
                "--max-count",
                "8",
                "--max-columns",
                "140",
                query,
                str(root),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except FileNotFoundError:
        return "Ripgrep not installed"
    body = out.stdout or "(no matches)"
    if len(body) > MAX_RG_OUTPUT:
        body = body[:MAX_RG_OUTPUT].rstrip() + "\n… (truncated narrow your query)"
    return body


# ==== Write and filesystem ops ====
def write_file(path: str, content: str, root: Path) -> str:
    p = _safe_path(path, root)
    p.parent.mkdir(parents=True, exist_ok=True)
    existed = p.exists()
    p.write_text(content, encoding="utf-8")
    return f"{'Updated' if existed else 'Created'} {path} ({len(content)} bytes)"


def _fs_delete(path: str, root: Path) -> str:
    p = _safe_path(path, root)
    if not p.exists():
        return f"File does not exist: {path}"
    if p.is_dir():
        return f"Refused: {path} is a directory (enable shell with /shell on for recursive removal)"
    p.unlink()
    return f"Deleted {path}"


def _fs_move(src: str, dst: str, root: Path) -> str:
    s = _safe_path(src, root)
    d = _safe_path(dst, root)
    if not s.exists():
        return f"Source does not exist: {src}"
    if d.exists():
        return f"Refused: destination already exists: {dst}"
    d.parent.mkdir(parents=True, exist_ok=True)
    s.rename(d)
    return f"Moved {src} → {dst}"


def _fs_mkdir(path: str, root: Path) -> str:
    p = _safe_path(path, root)
    if p.exists():
        if p.is_dir():
            return f"Directory already exists: {path}"
        return f"Path exists and is a file: {path}"
    p.mkdir(parents=True, exist_ok=True)
    return f"Created directory {path}"


# ==== Shell ====
def run_shell(command: str, root: Path) -> str:
    try:
        out = subprocess.run(
            ["bash", "-c", command],
            capture_output=True,
            text=True,
            timeout=int(os.getenv("GREENMELON_SHELL_TIMEOUT", "30")),
            cwd=str(root),
        )
    except subprocess.TimeoutExpired:
        return "Command timed out after 30s"
    except Exception as e:
        return f"Shell error: {type(e).__name__}: {e}"
    body = (out.stdout or "") + (("\n[stderr]\n" + out.stderr) if out.stderr else "")
    body = body or f"(exit {out.returncode}, no output)"
    if len(body) > MAX_SHELL_OUTPUT:
        body = body[:MAX_SHELL_OUTPUT].rstrip() + "\n… (truncated)"
    return body


# ==== Edit helpers ====
def _edit_no_match_hint(content: str, find: str, path: str) -> str:
    find_stripped = find.strip()
    if find_stripped and find_stripped in content:
        return (
            f"No exact match for find-string in {path}, but `find.strip()` "
            "*does* match. Re-issue the edit with leading/trailing whitespace "
            "matching the file (or trim them on both sides)."
        )
    first = next((ln for ln in find.splitlines() if ln.strip()), "")
    tokens = set(re.findall(r"\w+", first))
    if not tokens:
        return f"No match for find-string in {path}."
    best_score = 0
    best_idx = -1
    for i, line in enumerate(content.splitlines(), 1):
        score = len(tokens & set(re.findall(r"\w+", line)))
        if score > best_score:
            best_score = score
            best_idx = i
    if best_score < 2:
        return f"No match for find-string in {path}."
    lines = content.splitlines()
    lo = max(1, best_idx - 1)
    hi = min(len(lines), best_idx + 1)
    snippet = "\n".join(f"  {i:4d} {lines[i - 1]}" for i in range(lo, hi + 1))
    return (
        f"No match for find-string in {path}. Closest content in the file "
        f"is around line {best_idx}:\n{snippet}\n"
        "Re-issue the edit using the exact text shown above (including indent)."
    )


def count_lines(path: str, root: Path) -> str:
    p = _safe_path(path, root)
    if not p.exists():
        return f"File does not exist: {path}"
    if p.is_dir():
        return f"Path is a directory, not a file: {path}"
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        return f"{len(lines)} lines"
    except OSError as e:
        return f"Read error: {type(e).__name__}: {e}"


# ==== Tool schemas ====
TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a UTF-8 file. Returns up to 16KB from `offset` (default 0); continue with offset on truncation note.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to root"},
                    "offset": {
                        "type": "integer",
                        "description": "Byte offset, default 0",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ls",
            "description": "List entries in a directory (default: workspace root). Capped at 80 entries.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path; empty = root"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Ripgrep the workspace. Returns matching file:line:text lines. Start broad: a bare keyword or short substring. Only add regex anchors like `.*` or `^` after a broad query returns too many hits. If a query returns 0 matches, try a shorter or simpler one before concluding the thing doesn't exist.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Regex pattern. Prefer a bare keyword first.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Create or overwrite a file with full text content. Creates parent dirs. Requires user approval (diff preview).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string", "description": "Full file contents"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": (
                "Replace `find` with `replace` in path. `find` must match the file "
                "byte-for-byte (whitespace included). By default it must match "
                "exactly once — include surrounding context. Pass `replace_all=true` "
                "to replace every occurrence. Requires user approval (diff preview)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "find": {
                        "type": "string",
                        "description": "Exact text to find; include enough context to make it unique unless replace_all=true",
                    },
                    "replace": {"type": "string"},
                    "replace_all": {
                        "type": "boolean",
                        "description": "Replace every occurrence instead of requiring a unique match. Default false.",
                    },
                },
                "required": ["path", "find", "replace"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fs_op",
            "description": "Filesystem op. op='delete' (file only), 'move' (needs dst), 'mkdir'. All require user approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": ["delete", "move", "mkdir"],
                    },
                    "path": {"type": "string"},
                    "dst": {"type": "string", "description": "Destination for 'move'"},
                },
                "required": ["op", "path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": (
                "End this turn. Call this when you have answered the user or "
                "completed the requested work. The `summary` you pass is shown "
                "to the user as your final reply — make it complete and self-"
                "contained (1-5 sentences for short tasks, longer for "
                "explanations). Do not call any other tool after `finish`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Final reply shown to the user.",
                    },
                },
                "required": ["summary"],
            },
        },
    },
]

SYMBOLS_SCHEMA: dict = {
    "type": "function",
    "function": {
        "name": "symbols",
        "description": (
            "Look up where a symbol is defined. Returns name, kind, file:line for "
            "each match. Use this instead of `search` for finding function/class/"
            "export definitions — it's faster and less noisy. Prefix the name "
            "with '~' for substring search (e.g. '~parse' matches parse_args, "
            "parser, etc.)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Exact symbol name; prefix with '~' for substring match",
                },
                "kind": {
                    "type": "string",
                    "enum": [
                        "any",
                        "class",
                        "function",
                        "method",
                        "export",
                        "struct",
                        "enum",
                        "trait",
                        "type",
                        "module",
                    ],
                    "description": "Filter by symbol kind. Default: any.",
                },
            },
            "required": ["name"],
        },
    },
}

MAP_SUBTREE_SCHEMA: dict = {
    "type": "function",
    "function": {
        "name": "map_subtree",
        "description": (
            "Get a deeper directory listing for one subtree. Use when the global "
            "workspace map shows '…' for a directory you need to understand."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory path relative to root",
                },
            },
            "required": ["path"],
        },
    },
}

SHELL_SCHEMA: dict = {
    "type": "function",
    "function": {
        "name": "shell",
        "description": "Run a bash command in the workspace. 30s timeout, 6KB output cap. Requires user approval each call.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
            },
            "required": ["command"],
        },
    },
}

OUTLINE_SCHEMA: dict = {
    "type": "function",
    "function": {
        "name": "outline",
        "description": (
            "Get the structural outline of a file: every class with its "
            "methods (and line numbers), then top-level functions. Use this "
            "instead of `read` when you only need to know what a file contains "
            "or where things live."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to root"},
            },
            "required": ["path"],
        },
    },
}

VIEW_SYMBOL_SCHEMA: dict = {
    "type": "function",
    "function": {
        "name": "view_symbol",
        "description": (
            "Return the body of one function/method by name. Methods are "
            "indexed as `Class.method` — pass that form to disambiguate. "
            "Prefer this over paginating `read` when you only need one "
            "definition. Output capped at 12KB."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": (
                        "Symbol name. Use 'Class.method' for methods; prefix "
                        "with '~' for substring match."
                    ),
                },
                "path": {
                    "type": "string",
                    "description": "Optional file path to disambiguate same-named symbols.",
                },
            },
            "required": ["name"],
        },
    },
}


# ==== Validation ====
_VALIDATOR_SPECS: dict[str, list[tuple[str, type, str]]] = {
    "read": [("path", str, "non_empty")],
    "ls": [("path", str, "optional")],
    "search": [("query", str, "non_empty")],
    "write": [("path", str, "non_empty"), ("content", str, "type")],
    "edit": [
        ("path", str, "type"),
        ("find", str, "non_empty"),
        ("replace", str, "type"),
    ],
    "shell": [("command", str, "non_empty")],
    "symbols": [("name", str, "non_empty"), ("kind", str, "optional")],
    "map_subtree": [("path", str, "non_empty")],
    "outline": [("path", str, "non_empty")],
    "view_symbol": [("name", str, "non_empty"), ("path", str, "optional")],
    "finish": [("summary", str, "non_empty")],
}


def validate_args(name: str, args: dict) -> str | None:
    if not isinstance(args, dict):
        return f"error: {name} requires a JSON object of arguments, got {type(args).__name__}"

    if name == "fs_op":
        op = args.get("op")
        if op not in ("delete", "move", "mkdir"):
            return 'error: fs_op `op` must be "delete", "move", or "mkdir". Retry.'
        if not isinstance(args.get("path"), str) or not args["path"]:
            return 'error: fs_op requires {"op": ..., "path": str}. Retry.'
        if op == "move" and (not isinstance(args.get("dst"), str) or not args["dst"]):
            return 'error: fs_op op="move" requires {"dst": str}. Retry.'
        return None

    spec = _VALIDATOR_SPECS.get(name)
    if spec is None:
        return f"error: unknown tool {name}"
    for arg_name, arg_type, mode in spec:
        if arg_name in args:
            val = args[arg_name]
            if not isinstance(val, arg_type):
                return f"error: {name} {arg_name!r} must be {arg_type.__name__}. Retry."
            if mode == "non_empty" and not val:
                return f"error: {name} requires non-empty {arg_name!r}. Retry."
        elif mode != "optional":
            return (
                f"error: {name} requires {arg_name!r} of type "
                f"{arg_type.__name__}. Retry."
            )
    return None


def _confirm(
    permission_cb, title: str, preview: list[tuple[str, str, int | None]]
) -> bool:
    if permission_cb is None:
        return False
    try:
        return bool(permission_cb(title, preview))
    except Exception:
        return False


# ==== Normalize and dispatch ====
def normalize_call(name: str, args: dict) -> tuple[str, dict]:
    if name in _LEGACY_FS_OPS:
        op = _LEGACY_FS_OPS[name]
        if op == "move":
            args = {
                "op": "move",
                "path": args.get("src", ""),
                "dst": args.get("dst", ""),
            }
        else:
            args = {"op": op, "path": args.get("path", "")}
        return "fs_op", args
    name = _LEGACY_NAME_ALIASES.get(name, name)
    arg_map = _LEGACY_ARG_ALIASES.get(name)
    if arg_map and isinstance(args, dict):
        args = {arg_map.get(k, k): v for k, v in args.items()}
    return name, args


def dispatch(
    name: str,
    args: dict,
    root: Path,
    permission_cb=None,
    context: dict | None = None,
) -> str:
    name, args = normalize_call(name, args)
    try:
        if name == "read":
            path = args["path"]
            result = read_file(
                path,
                root,
                offset=int(args.get("offset", 0) or 0),
            )
            if "[truncated:" in result:
                cache = (context or {}).get("workspace_cache")
                if cache is not None:
                    try:
                        p = _safe_path(path, root)
                        full = p.read_bytes()
                        sha = hashlib.sha1(full).hexdigest()
                        summary = cache.get_summary(path, sha)
                        if summary:
                            result += (
                                "\n\n[Full-file summary — use this to decide "
                                "whether to keep paginating]\n" + summary
                            )
                    except (ValueError, OSError):
                        pass
            return result
        if name == "ls":
            return list_dir(args.get("path", ""), root)
        if name == "search":
            return ripgrep(args["query"], root)
        if name == "write":
            path = args["path"]
            content = args["content"]
            try:
                p = _safe_path(path, root)
            except ValueError as e:
                return str(e)
            is_new = not p.exists()
            old = "" if is_new else p.read_text(encoding="utf-8", errors="replace")
            preview = _diff_preview(old, content, path, is_new)
            title = f"Create file: {path}" if is_new else f"Overwrite file: {path}"
            if not _confirm(permission_cb, title, preview):
                return "Denied by user."
            return write_file(path, content, root)
        if name == "edit":
            path = args["path"]
            find = args["find"]
            replace = args["replace"]
            replace_all = bool(args.get("replace_all", False))
            try:
                p = _safe_path(path, root)
            except ValueError as e:
                return str(e)
            if not p.exists():
                return f"File does not exist: {path}"
            old = p.read_text(encoding="utf-8")
            count = old.count(find)
            if count == 0:
                return _edit_no_match_hint(old, find, path)
            if count > 1 and not replace_all:
                return (
                    f"Refused: find-string matches {count} times in {path}. "
                    "Either include more context to make it unique, or pass "
                    "`replace_all`: true to replace every occurrence."
                )
            new = old.replace(find, replace, -1 if replace_all else 1)
            preview = _diff_preview(old, new, path, is_new=False)
            title = f"Edit file: {path}" + (
                f" ({count} replacements)" if replace_all and count > 1 else ""
            )
            if not _confirm(permission_cb, title, preview):
                return "Denied by user."
            p.write_text(new, encoding="utf-8")
            return (
                f"Edited {path} ({count if replace_all else 1} "
                f"replacement{'s' if (replace_all and count != 1) else ''})"
            )
        if name == "fs_op":
            op = args["op"]
            path = args["path"]
            if op == "delete":
                try:
                    p = _safe_path(path, root)
                except ValueError as e:
                    return str(e)
                if not p.exists():
                    return f"File does not exist: {path}"
                preview: list[tuple[str, str, int | None]] = [
                    ("h", f"Delete file: {path}", None)
                ]
                try:
                    for i, line in enumerate(
                        p.read_text(encoding="utf-8", errors="replace").splitlines(), 1
                    ):
                        preview.append(("-", line, i))
                except Exception:
                    preview.append((" ", "(binary or unreadable file)", None))
                if not _confirm(permission_cb, f"Delete file: {path}", preview):
                    return "Denied by user."
                return _fs_delete(path, root)
            if op == "move":
                dst = args["dst"]
                preview = [("h", f"Move {path} → {dst}", None)]
                if not _confirm(permission_cb, "Move file", preview):
                    return "Denied by user."
                return _fs_move(path, dst, root)
            if op == "mkdir":
                return _fs_mkdir(path, root)
        if name == "shell":
            command = args["command"]
            preview = [("h", "$ shell command", None), (" ", command, None)]
            if not _confirm(permission_cb, "Run shell command", preview):
                return "Denied by user."
            return run_shell(command, root)
        if name == "symbols":
            idx = (context or {}).get("symbol_index")
            if not idx:
                return (
                    "Symbol index not yet built. Try `search` for now; the index "
                    "becomes available after warmup completes."
                )
            results = _symbols_mod.lookup(
                idx, args["name"], args.get("kind", "any") or "any"
            )
            return _symbols_mod.format_results(results)
        if name == "map_subtree":
            path = args["path"].strip().strip("/")
            try:
                sub = _safe_path(path, root)
            except ValueError as e:
                return str(e)
            if not sub.exists():
                return f"Directory does not exist: {path}"
            if not sub.is_dir():
                return f"Not a directory: {path}"
            return build_workspace_map(
                root,
                subroot=path,
                max_depth=5,
                max_entries=200,
                max_chars=4000,
            )
        if name == "outline":
            return view_outline(
                args["path"],
                root,
                workspace_cache=(context or {}).get("workspace_cache"),
            )
        if name == "view_symbol":
            return view_symbol(
                args["name"],
                root,
                symbol_index=(context or {}).get("symbol_index"),
                path_hint=args.get("path"),
            )
        if name == "finish":
            return args.get("summary", "")
        return f"Unknown tool: {name}"
    except Exception as e:
        return f"Generic exception: {type(e).__name__}: {e}"
