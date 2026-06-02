"""Symbol extractors shared by summarize.py and symbols.py, language specific.

Each extractor returns a LangInfo with a "symbols" list and display extras
the summarizer needs.
"""

import re
from dataclasses import dataclass, field

CODE_EXTS = (".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".rb")


# ==== Shared ====
@dataclass
class LangInfo:
    # Symbol tuples: (name, line, kind, parent).
    symbols: list[tuple[str, int, str, str | None]] = field(default_factory=list)
    imports: int = 0
    exports: list[str] = field(default_factory=list)
    package: str | None = None


def _line_of(content: str, pos: int) -> int:
    return content.count("\n", 0, pos) + 1


def _scan(
    pattern: re.Pattern, content: str, kind: str
) -> list[tuple[str, int, str, str | None]]:
    return [
        (m.group(1), _line_of(content, m.start()), kind, None)
        for m in pattern.finditer(content)
    ]


# ==== Python ====
_PY_CLASS_BARE = re.compile(r"class\s+([A-Za-z_]\w*)")
_PY_DEF_BARE = re.compile(r"(?:async\s+)?def\s+([A-Za-z_]\w*)")
_PY_IMPORT = re.compile(r"^(?:import|from)\s+\S", re.M)


def extract_python(content: str) -> LangInfo:
    info = LangInfo()
    # Stack: (indent, kind, name).
    stack: list[tuple[int, str, str]] = []
    for line_no, line in enumerate(content.splitlines(), 1):
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(stripped)
        while stack and stack[-1][0] >= indent:
            stack.pop()
        m = _PY_CLASS_BARE.match(stripped)
        if m:
            name = m.group(1)
            parent = next((n for _, k, n in reversed(stack) if k == "class"), None)
            info.symbols.append((name, line_no, "class", parent))
            stack.append((indent, "class", name))
            continue
        m = _PY_DEF_BARE.match(stripped)
        if m:
            name = m.group(1)
            if stack and stack[-1][1] == "class":
                parent = stack[-1][2]
                kind = "method"
            else:
                parent = None
                kind = "function"
            info.symbols.append((name, line_no, kind, parent))
            stack.append((indent, "def", name))
    info.imports = len(_PY_IMPORT.findall(content))
    return info


# ==== TypeScript and JavaScript ====
_TS_EXPORT = re.compile(
    r"^\s*export\s+(?:default\s+)?(?:async\s+)?"
    r"(?:function|class|const|let|var|interface|type|enum)\s+"
    r"([A-Za-z_$][\w$]*)",
    re.M,
)
_TS_FUNC = re.compile(r"^\s*(?:async\s+)?function\s+([A-Za-z_$][\w$]*)", re.M)
_TS_CLASS = re.compile(r"^\s*class\s+([A-Za-z_$][\w$]*)", re.M)
_TS_INTERFACE = re.compile(r"^\s*(?:export\s+)?interface\s+([A-Za-z_$][\w$]*)", re.M)
_TS_TYPE = re.compile(r"^\s*(?:export\s+)?type\s+([A-Za-z_$][\w$]*)\s*=", re.M)
_TS_IMPORT = re.compile(r"^\s*import\s+.+\s+from\s+", re.M)


def extract_ts(content: str) -> LangInfo:
    info = LangInfo()
    info.symbols.extend(_scan(_TS_CLASS, content, "class"))
    info.symbols.extend(_scan(_TS_FUNC, content, "function"))
    info.symbols.extend(_scan(_TS_INTERFACE, content, "type"))
    info.symbols.extend(_scan(_TS_TYPE, content, "type"))
    info.exports = _TS_EXPORT.findall(content)
    for name in info.exports:
        m = re.search(
            rf"^\s*export\s+(?:default\s+)?(?:async\s+)?"
            rf"(?:function|class|const|let|var|interface|type|enum)\s+"
            rf"{re.escape(name)}\b",
            content,
            re.M,
        )
        if m:
            info.symbols.append((name, _line_of(content, m.start()), "export"))
    info.imports = len(_TS_IMPORT.findall(content))
    return info


# ==== Rust ====
_RS_FN = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)", re.M
)
_RS_STRUCT = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?struct\s+([A-Za-z_]\w*)", re.M)
_RS_ENUM = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?enum\s+([A-Za-z_]\w*)", re.M)
_RS_TRAIT = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?trait\s+([A-Za-z_]\w*)", re.M)


def extract_rust(content: str) -> LangInfo:
    info = LangInfo()
    info.symbols.extend(_scan(_RS_STRUCT, content, "struct"))
    info.symbols.extend(_scan(_RS_ENUM, content, "enum"))
    info.symbols.extend(_scan(_RS_TRAIT, content, "trait"))
    info.symbols.extend(_scan(_RS_FN, content, "function"))
    return info


# ==== Go ====
_GO_FUNC = re.compile(r"^\s*func\s+(?:\([^)]*\)\s+)?([A-Za-z_]\w*)", re.M)
_GO_TYPE = re.compile(r"^\s*type\s+([A-Za-z_]\w*)", re.M)
_GO_PKG = re.compile(r"^\s*package\s+(\w+)", re.M)


def extract_go(content: str) -> LangInfo:
    info = LangInfo()
    info.symbols.extend(_scan(_GO_TYPE, content, "type"))
    info.symbols.extend(_scan(_GO_FUNC, content, "function"))
    m = _GO_PKG.search(content)
    if m:
        info.package = m.group(1)
    return info


# ==== Ruby ====
_RB_CLASS = re.compile(r"^\s*class\s+([A-Z][\w:]*)", re.M)
_RB_MODULE = re.compile(r"^\s*module\s+([A-Z][\w:]*)", re.M)
_RB_DEF = re.compile(r"^\s*def\s+([\w?!=]+)", re.M)


def extract_ruby(content: str) -> LangInfo:
    info = LangInfo()
    info.symbols.extend(_scan(_RB_MODULE, content, "module"))
    info.symbols.extend(_scan(_RB_CLASS, content, "class"))
    info.symbols.extend(_scan(_RB_DEF, content, "function"))
    return info


# ==== Dispatch ====
def _ext(path: str) -> str:
    name = path.rsplit("/", 1)[-1]
    if "." not in name:
        return ""
    return "." + name.rsplit(".", 1)[-1].lower()


def extract_for_path(path: str, content: str) -> LangInfo:
    ext = _ext(path)
    if ext == ".py":
        return extract_python(content)
    if ext in (".ts", ".tsx", ".js", ".jsx"):
        return extract_ts(content)
    if ext == ".rs":
        return extract_rust(content)
    if ext == ".go":
        return extract_go(content)
    if ext == ".rb":
        return extract_ruby(content)
    return LangInfo()
