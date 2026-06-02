"""Workspace Map: the directory tree the model sees at startup."""

import subprocess
from pathlib import Path

# ==== Config ====
SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "node_modules",
    ".idea",
    ".vscode",
    "dist",
    "build",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".next",
    ".cache",
    "target",
}

MAX_ENTRIES = 80
MAX_DEPTH = 3
MAX_CHARS = 2400
MAX_BLURBS = 8
BLURB_EXTS = (".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".rb", ".md", ".toml")


# ==== File listing ====
def _git_files(root: Path) -> list[str] | None:
    try:
        r = subprocess.run(
            ["git", "-C", str(root), "ls-files"],
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    return [line for line in r.stdout.splitlines() if line.strip()]


def _walk_files(root: Path) -> list[str]:
    out: list[str] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        try:
            rel = p.relative_to(root)
        except ValueError:
            continue
        if _filtered(rel.parts):
            continue
        out.append(str(rel))
        if len(out) > MAX_ENTRIES * 8:
            break
    return out


def _filtered(parts: tuple[str, ...]) -> bool:
    if len(parts) > MAX_DEPTH + 1:
        return True
    for part in parts[:-1]:
        if part in SKIP_DIRS or part.startswith("."):
            return True
    return parts[-1].startswith(".")


def list_workspace_files(root: Path) -> list[Path]:
    files = _git_files(root)
    if files:
        out: list[Path] = []
        for f in files:
            parts = tuple(Path(f).parts)
            if any(p in SKIP_DIRS or p.startswith(".") for p in parts[:-1]):
                continue
            if parts and parts[-1].startswith("."):
                continue
            out.append(root / f)
        return out

    out = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        try:
            rel = p.relative_to(root)
        except ValueError:
            continue
        parts = rel.parts
        if any(part in SKIP_DIRS or part.startswith(".") for part in parts[:-1]):
            continue
        if parts and parts[-1].startswith("."):
            continue
        out.append(p)
    return out


# ==== Map building ====
def _blurb(path: Path) -> str | None:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for _ in range(8):
                line = f.readline()
                if not line:
                    return None
                s = line.strip()
                if not s or s.startswith("#!"):
                    continue
                if s.startswith(("#", "//")):
                    return s.lstrip("#/ ").strip()[:60] or None
                if s.startswith('"""') or s.startswith("'''"):
                    rest = s.strip('"').strip("'").strip()
                    if rest and not rest.startswith(('"""', "'''")):
                        return rest[:60]
                    return None
                return None
    except OSError:
        return None
    return None


def build_workspace_map(
    root: Path,
    *,
    subroot: str | None = None,
    max_depth: int = MAX_DEPTH,
    max_entries: int = MAX_ENTRIES,
    max_chars: int = MAX_CHARS,
    dir_summaries: dict[str, str] | None = None,
) -> str:
    files = _git_files(root)
    if not files:
        files = _walk_files(root)

    subroot_parts: tuple[str, ...] = ()
    display_root = root.name
    if subroot:
        subroot_parts = tuple(p for p in subroot.replace("\\", "/").split("/") if p)
        display_root = "/".join(subroot_parts) or root.name

    cleaned: list[str] = []
    for f in files:
        parts = tuple(Path(f).parts)
        if subroot_parts:
            if parts[: len(subroot_parts)] != subroot_parts:
                continue
            parts = parts[len(subroot_parts) :]
            if not parts:
                continue
        if _filtered_dyn(parts, max_depth):
            continue
        cleaned.append("/".join(parts))
    cleaned.sort()

    tree: dict = {}
    for f in cleaned:
        parts = f.split("/")
        cur = tree
        for part in parts[:-1]:
            nxt = cur.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cur[part] = nxt
            cur = nxt
        cur.setdefault(parts[-1], None)

    lines: list[str] = [f"Workspace map (root: {display_root}/):"]
    count = [0]
    blurbs_left = [MAX_BLURBS]
    truncated = [False]
    dir_summaries = dir_summaries or {}

    def render(node: dict, depth: int, parents: list[str]) -> None:
        items = sorted(
            node.items(),
            key=lambda kv: (kv[1] is None, kv[0].lower()),
        )
        for name, child in items:
            if count[0] >= max_entries:
                truncated[0] = True
                return
            count[0] += 1
            indent = "  " * (depth + 1)
            if isinstance(child, dict):
                dir_line = f"{indent}{name}/"
                full_dir_parts = list(subroot_parts) + parents + [name]
                dir_key = "/".join(full_dir_parts)
                summary = dir_summaries.get(dir_key)
                if summary:
                    dir_line += f"   — {summary[:60]}"
                lines.append(dir_line)
                render(child, depth + 1, parents + [name])
            else:
                line = f"{indent}{name}"
                if blurbs_left[0] > 0 and depth <= 1 and name.endswith(BLURB_EXTS):
                    full = root.joinpath(*subroot_parts, *parents, name)
                    b = _blurb(full)
                    if b:
                        line += f"   — {b}"
                        blurbs_left[0] -= 1
                lines.append(line)

    render(tree, 0, [])
    if truncated[0]:
        lines.append("  …")

    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n  …"
    return text


def _filtered_dyn(parts: tuple[str, ...], max_depth: int) -> bool:
    if len(parts) > max_depth + 1:
        return True
    for part in parts[:-1]:
        if part in SKIP_DIRS or part.startswith("."):
            return True
    return parts[-1].startswith(".")
