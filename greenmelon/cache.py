"""On-disk cache and usage stats for GreenMelon, at "~/.greenmelon'.
Cache lives outside of project directory, no need to update .gitignore
"""

import hashlib
import json
import os
import re
import time
from pathlib import Path

# ==== Config ====
DATA_DIRNAME = ".greenmelon"
CACHE_VERSION = 2
FLUSH_DEBOUNCE_SEC = 2.0


# ==== Helpers ====
def _data_home() -> Path:
    return Path.home() / DATA_DIRNAME


def _project_slug(root: Path) -> str:
    resolved = root.resolve()
    digest = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:10]
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", resolved.name) or "root"
    return f"{name[:40]}-{digest}"


def _atomic_write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def _load_json(path: Path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return default


class WorkspaceCache:
    def __init__(self, root: Path):
        self.root = root
        self.dir = _data_home() / "projects" / _project_slug(root)

        version = _load_json(self.dir / "version", None)
        if version != CACHE_VERSION and self.dir.exists():
            for fname in ("summaries.json", "dir_summaries.json", "symbols.json"):
                p = self.dir / fname
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass

        self._summaries: dict[str, dict] = _load_json(self.dir / "summaries.json", {})
        if not isinstance(self._summaries, dict):
            self._summaries = {}
        self._dir_summaries: dict[str, str] = _load_json(
            self.dir / "dir_summaries.json", {}
        )
        if not isinstance(self._dir_summaries, dict):
            self._dir_summaries = {}
        self._symbols: dict = _load_json(self.dir / "symbols.json", {})
        if not isinstance(self._symbols, dict):
            self._symbols = {"by_name": {}, "file_sha": {}}
        self._symbols.setdefault("by_name", {})
        self._symbols.setdefault("file_sha", {})

        self._dirty: set[str] = set()
        self._last_flush = 0.0

    # ==== File level ====
    def get_summary(self, path: str, sha1: str) -> str | None:
        entry = self._summaries.get(path)
        if not isinstance(entry, dict):
            return None
        if entry.get("sha1") != sha1:
            return None
        s = entry.get("summary")
        return s if isinstance(s, str) else None

    def put_summary(self, path: str, sha1: str, summary: str) -> None:
        self._summaries[path] = {"sha1": sha1, "summary": summary}
        self._dirty.add("summaries")
        self._maybe_flush()

    def all_summaries(self) -> dict[str, dict]:
        return self._summaries

    # ==== Directory level ====
    def get_dir_summaries(self) -> dict[str, str]:
        return self._dir_summaries

    def put_dir_summaries(self, d: dict[str, str]) -> None:
        self._dir_summaries = dict(d)
        self._dirty.add("dir_summaries")
        self._maybe_flush()

    # ==== Symbol index ====
    def get_symbols(self) -> dict:
        return self._symbols

    def put_symbols(self, by_name: dict, file_sha: dict) -> None:
        self._symbols = {"by_name": by_name, "file_sha": file_sha}
        self._dirty.add("symbols")
        self._maybe_flush()

    # ==== Flush ====
    def _maybe_flush(self) -> None:
        now = time.monotonic()
        if now - self._last_flush >= FLUSH_DEBOUNCE_SEC:
            self.flush()

    def flush(self) -> None:
        if not self._dirty:
            return
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(self.dir / "version", CACHE_VERSION)
            if "summaries" in self._dirty:
                _atomic_write_json(self.dir / "summaries.json", self._summaries)
            if "dir_summaries" in self._dirty:
                _atomic_write_json(self.dir / "dir_summaries.json", self._dir_summaries)
            if "symbols" in self._dirty:
                _atomic_write_json(self.dir / "symbols.json", self._symbols)
            self._dirty.clear()
            self._last_flush = time.monotonic()
        except OSError:
            pass
