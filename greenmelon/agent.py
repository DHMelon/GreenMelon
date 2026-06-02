"""Agent Loop: the bridge between the user, the Ollama model, and the tools."""

import hashlib
import json
import os
import re
from pathlib import Path

from .cache import WorkspaceCache
from .ollama_client import OllamaClient
from .summarize import is_read_error, summarize_file_content
from .tools import (
    MAP_SUBTREE_SCHEMA,
    OUTLINE_SCHEMA,
    SHELL_SCHEMA,
    SYMBOLS_SCHEMA,
    TOOL_SCHEMAS,
    VIEW_SYMBOL_SCHEMA,
    dispatch,
    normalize_call,
    validate_args,
)
from .workspace_map import build_workspace_map

# ==== System prompts ====
SYSTEM_PROMPT_BASE = """You are GreenMelon, a local coding assistant. You run on the user's hardware.

Core rules:
- Use tools to inspect files before answering questions about code. Never describe code you have not read this session.
- Tool calls go through the function-calling API only. Never describe, narrate, or print a tool call in your text (e.g. lines like `→ search({...})` or `Let me call view_symbol(...)`). If a tool result has not appeared above as a `tool` message, the call did not happen — make the actual call instead of writing about it.
- To create or modify a file, use `write` or `edit` — never paste code in chat as a substitute.
- Start every `search` with a bare keyword or short substring. If it returns 0 matches, retry with something broader (drop anchors, shorten the keyword) before concluding the thing does not exist.
- If a tool returns "Denied by user.", acknowledge briefly and stop — do not retry.
- Keep working until the task is actually done. A tool that returns nothing, an error, or an unexpected result is information, not a dead end — adjust your approach (broaden the search, open a different file, read more context, try another tool) and continue. Do not stop halfway, and do not hand the task back to the user as a plan or a code snippet when you could carry it out yourself with tools.
- Call `finish` only when the work is genuinely complete or you are truly blocked — then pass a concise summary, and if you are blocked, say exactly what blocked you. Finishing ends the turn cleanly; do not call any tool after `finish`.
- A system message tagged `[Active task]` is appended at the end of the conversation on every step — it restates the goal. Treat it as the source of truth for what you are doing.
"""

SYSTEM_PROMPT_ADDITIONS_FULL = """
Navigation tools (faster than `read` on big files):
- `symbols` — find where a name is defined; methods are indexed as `Class.method`; prefix with `~` for substring match.
- `outline <path>` — file structure (classes, methods, top-level funcs with line numbers).
- `view_symbol("ClassName.method")` — one function body, capped at 12KB.
- `map_subtree` — drill into a directory shown as `…` in the workspace map.

The system message titled "Code outline:" already lists per-file structure for the whole workspace — check it before any tool call.

Older file reads in your history may appear as `[summary of <path>] …`. Those are structural outlines of files you already read — re-call `read` (or `view_symbol`) when you need actual bytes.

For complex requests (touches multiple files, requires search + read + edit, or you cannot see the answer in one tool call): start your response with a brief numbered plan (3-7 steps, one sentence each), then begin tool calls.

Match length to task: terse for chat, full content when writing files. The terminal renders Markdown: use `# headings`, **bold**, *italic* and `code` for longer answers. Keep short chat replies plain.

Example tool flow (the arrows below represent the underlying tool API —
they are NOT what you write in your reply; never echo this format):
  User: Where are messages drawn?
  [tool_call] symbols({"name":"~draw"})
  [tool_result] "TUI._draw_log (greenmelon/tui.py:346)."
  [tool_call] finish({"summary":"TUI._draw_log at greenmelon/tui.py:346."})
"""

SYSTEM_PROMPT_ADDITIONS_SMALL = """
The system message "Code outline:" lists every file with its classes and functions — read it before you search or open files. Use `ls` to explore folders.
- If the request has more than one step, first write a short numbered list of the steps, then do them one at a time.
- Never call the same tool with the same arguments twice — if you already have that result, use it and move to the next step.
- Work the whole task, not just the first step. After each tool result, take the next concrete action. If a result is empty or an error, try a different query, file, or tool instead of stopping.
- Call `finish` only once the user's request is fully handled — not after a single step. If you are truly stuck, finish anyway and say what stopped you. Keep replies short; the terminal renders Markdown.
"""

# ==== Limits and patterns ====
MAX_TOOL_HOPS = 24
MAX_LOOP_WINDOW = 6
LOOP_DISABLE_STRIKES = 3
MAX_USER_TURNS = 6
MAX_TOOL_RESULT_KEPT = 4000
MAX_OUTLINE_DIGEST_CHARS = 10000
MAX_EMPTY_STOP_RETRIES = 3
INTENT_RE = re.compile(
    r"\b(?:I[' ]?ll|I will|I[' ]?m going to|I am going to|Let me)\s+"
    r"(?:now\s+|go\s+ahead\s+and\s+|just\s+)?"
    r"(?:edit|change|update|modify|refactor|rename|add|create|write|"
    r"implement|fix|apply|make|do|handle|proceed|start|begin|perform)",
    re.IGNORECASE,
)

CODE_FENCE_RE = re.compile(r"^\s*```", re.MULTILINE)
ACTION_REQUEST_RE = re.compile(
    r"\b(write|add|create|edit|implement|fix|refactor|rename|update|"
    r"modify|change|insert|delete|remove|generate)\b",
    re.IGNORECASE,
)
_TRUNCATE_LIMITS: dict[str, int] = {
    "search": 6000,
    "symbols": 6000,
    "map_subtree": 6000,
    "outline": 6000,
    "view_symbol": 10000,
    "shell": 3000,
}

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_TOOL_RESP_RE = re.compile(
    r"<tool_response>.*?</tool_response>\s*", re.DOTALL | re.IGNORECASE
)
_INLINE_TOOL_RE = re.compile(
    r'\{\s*"name"\s*:\s*"([a-zA-Z_]+)"\s*,\s*"arguments"\s*:\s*(\{.*?\})\s*\}',
    re.DOTALL,
)

# Mistral/Devstral: `name[ARGS]{json}`.
_INLINE_ARGS_RE = re.compile(r"([a-zA-Z_]\w*)\s*\[ARGS\]")
_PLAN_LINE_RE = re.compile(r"^\s*(\d{1,2})[.)]\s+(.+?)\s*$")
_MUTATING = {"write", "edit", "fs_op"}


# ==== Helpers ====
def _describe_call(name: str, args: dict) -> str:
    """One-line label for the tool log / notification UI."""
    if name == "fs_op":
        op = (args.get("op") or "?").title()
        path = args.get("path", "?")
        if args.get("op") == "move" and args.get("dst"):
            return f"{op} {path} → {args['dst']}"
        return f"{op} {path}"
    if name == "shell":
        cmd = args.get("command", "") or ""
        return f"Shell: {cmd[:60]}" + ("..." if len(cmd) > 60 else "")
    if name == "symbols":
        kind = args.get("kind")
        suffix = f" ({kind})" if kind and kind != "any" else ""
        return f"Symbol: {args.get('name', '?')}{suffix}"
    if name == "view_symbol":
        name_arg = args.get("name", "?")
        path = args.get("path")
        return f"View {name_arg}" + (f" in {path}" if path else "")
    if name == "search":
        return f"Search: {args.get('query', '')!r}"
    if name == "finish":
        return "Finish"
    verb = {
        "read": "Read",
        "ls": "List",
        "write": "Write",
        "edit": "Edit",
        "outline": "Outline",
        "map_subtree": "Map subtree",
    }.get(name, name.title())
    return f"{verb} {args.get('path') or '.'}"


def _strip_think(text: str) -> str:
    """Strip model-internal wrappers from reply."""
    if not text:
        return text
    low = text.lower()
    if "<think>" in low:
        text = _THINK_RE.sub("", text)
    if "<tool_response>" in low:
        text = _TOOL_RESP_RE.sub("", text)
    return text.lstrip()


def _parse_plan(text: str) -> list[str] | None:
    nums: list[int] = []
    steps: list[str] = []
    for line in text.splitlines():
        m = _PLAN_LINE_RE.match(line)
        if m:
            nums.append(int(m.group(1)))
            steps.append(m.group(2).strip()[:100])
    if len(steps) >= 2 and nums == list(range(1, len(nums) + 1)):
        return steps[:8]
    return None


# ==== Agent ====
class Agent:
    def __init__(
        self,
        client: OllamaClient,
        root: Path,
        permission_cb=None,
        notify_cb=None,
        shell_enabled: bool = True,
        loop=None,
    ):
        self.client = client
        self.root = root
        self.activity: str | None = None
        self.total_tokens: int = 0
        self.last_prompt_tokens: int = 0
        self.permission_cb = permission_cb
        self.notify_cb = notify_cb
        self.shell_enabled = shell_enabled
        self._loop = loop

        self._max_hops = MAX_TOOL_HOPS
        _env_hops = os.environ.get("GREENMELON_MAX_HOPS")
        if _env_hops and _env_hops.isdigit() and int(_env_hops) > 0:
            self._max_hops = int(_env_hops)

        self._small_model = bool(getattr(client, "is_small_model", False))

        self._cache = WorkspaceCache(root)
        self._map_text = build_workspace_map(
            root, dir_summaries=self._cache.get_dir_summaries()
        )
        self._map_dirty = False

        # Summaries from disk cache, this is the main optimization point I attempted to lean on.
        self._read_summaries: dict[str, str] = {
            path: entry["summary"]
            for path, entry in self._cache.all_summaries().items()
            if isinstance(entry, dict) and isinstance(entry.get("summary"), str)
        }
        self._outline_digest = self._build_outline_digest()
        self.messages: list[dict] = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "system", "content": self._map_text},
            {"role": "system", "content": self._outline_digest},
        ]
        self._summary_cache: dict[tuple[str, str], str] = {}
        self._symbol_index: dict | None = None

        # Anchor + Plan checklist
        self._anchor: dict | None = None
        self._plan: list[str] | None = None

    def _system_prompt(self) -> str:
        additions = (
            SYSTEM_PROMPT_ADDITIONS_SMALL
            if self._small_model
            else SYSTEM_PROMPT_ADDITIONS_FULL
        )
        return SYSTEM_PROMPT_BASE + additions

    # ==== Workspace map and outline digest ====
    def workspace_map(self) -> str:
        if self._map_dirty:
            self._map_text = build_workspace_map(
                self.root, dir_summaries=self._cache.get_dir_summaries()
            )
            self._outline_digest = self._build_outline_digest()
            self.messages[1] = {"role": "system", "content": self._map_text}
            if len(self.messages) >= 3:
                self.messages[2] = {
                    "role": "system",
                    "content": self._outline_digest,
                }
            self._map_dirty = False
        return self._map_text

    def force_rebuild_map(self) -> str:
        self._map_dirty = True
        return self.workspace_map()

    def _build_outline_digest(self) -> str:
        if not self._read_summaries:
            return (
                "Code outline: (none cached yet warmup will populate this; "
                "use `outline <path>` on demand)"
            )

        def _score(item: tuple[str, str]) -> int:
            return -len(item[1].splitlines())

        entries = sorted(self._read_summaries.items(), key=_score)
        lines: list[str] = ["Code outline (file → symbols):"]
        used = len(lines[0])
        for path, summary in entries:
            collapsed = " · ".join(
                ln.strip()
                for ln in summary.splitlines()
                if ln.strip() and not ln.strip().startswith("(")
            )
            if not collapsed:
                continue
            if len(collapsed) > 260:
                collapsed = collapsed[:259] + "…"
            line = f"  {path} — {collapsed}"
            if used + len(line) + 1 > MAX_OUTLINE_DIGEST_CHARS:
                lines.append(
                    "  … (digest truncated — use `outline <path>` for the rest)"
                )
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines)

    # ==== Tool surface ====
    def _tool_schemas(self) -> list[dict]:
        if self._small_model:
            base = list(TOOL_SCHEMAS)
        else:
            base = TOOL_SCHEMAS + [
                SYMBOLS_SCHEMA,
                OUTLINE_SCHEMA,
                VIEW_SYMBOL_SCHEMA,
                MAP_SUBTREE_SCHEMA,
            ]
        if self.shell_enabled:
            return base + [SHELL_SCHEMA]
        return base

    # ==== Notifications ====
    def _notify(self, desc: str, status: str = "done"):
        if self.notify_cb:
            try:
                self.notify_cb(desc, status)
            except Exception:
                pass

    # ==== Read summary and warmup ====
    async def _capture_read_summary(self, path: str, result: str) -> None:
        if not path or not result or is_read_error(result):
            return
        try:
            full = (self.root / path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        try:
            summary = await summarize_file_content(
                path,
                full,
                client=self.client,
                cache=self._summary_cache,
                workspace_cache=self._cache,
            )
        except Exception:
            return
        if summary:
            self._read_summaries[path] = summary
            self._outline_digest = self._build_outline_digest()
            if len(self.messages) >= 3:
                self.messages[2] = {
                    "role": "system",
                    "content": self._outline_digest,
                }

    def shutdown(self) -> None:
        try:
            self._cache.flush()
        except Exception:
            pass

    def warmup(self, progress_cb=None) -> None:
        from . import symbols as _symbols
        from .workspace_map import list_workspace_files

        try:
            files = list_workspace_files(self.root)
            self._symbol_index = _symbols.build_symbol_index(
                self.root, files, self._cache, progress_cb=progress_cb
            )
            file_sums = _symbols.build_file_summaries(
                self.root,
                files,
                self._cache,
                progress_cb=progress_cb,
                client=self.client if self._loop is not None else None,
                loop=self._loop,
            )
            self._read_summaries.update(file_sums)
            dir_sums = _symbols.build_dir_summaries(
                self.root, files, self._cache, progress_cb=progress_cb
            )
            self._map_text = build_workspace_map(self.root, dir_summaries=dir_sums)
            self._outline_digest = self._build_outline_digest()
            if len(self.messages) >= 2:
                self.messages[1] = {"role": "system", "content": self._map_text}
            if len(self.messages) >= 3:
                self.messages[2] = {
                    "role": "system",
                    "content": self._outline_digest,
                }
            self._map_dirty = False
            self._cache.flush()
        finally:
            if progress_cb:
                try:
                    progress_cb(None, 0, 0)
                except Exception:
                    pass

    # ==== History management ====
    def _trim_history(self) -> None:
        user_indices = [
            i for i, m in enumerate(self.messages) if m.get("role") == "user"
        ]
        if len(user_indices) > MAX_USER_TURNS:
            keep_from = user_indices[-MAX_USER_TURNS]
            n_system = next(
                (i for i, m in enumerate(self.messages) if m.get("role") != "system"),
                len(self.messages),
            )
            self.messages = self.messages[:n_system] + self.messages[keep_from:]
            user_indices = [
                i for i, m in enumerate(self.messages) if m.get("role") == "user"
            ]

        if not user_indices:
            return
        latest_turn_start = user_indices[-1]

        for i, m in enumerate(self.messages):
            if i >= latest_turn_start:
                break
            if m.get("role") != "tool":
                continue
            if m.get("name") in ("read", "read_file"):
                continue
            content = m.get("content") or ""
            tname = m.get("name", "tool")
            limit = _TRUNCATE_LIMITS.get(tname, MAX_TOOL_RESULT_KEPT)
            if len(content) > limit and not content.startswith("[elided"):
                m["content"] = f"[elided — {tname} returned {len(content)} chars]"
        read_msgs: list[tuple[int, str]] = []
        for i, m in enumerate(self.messages):
            if m.get("role") != "tool" or m.get("name") not in ("read", "read_file"):
                continue
            path = self._find_read_path(i)
            if not path:
                continue
            read_msgs.append((i, path))

        if not read_msgs:
            return
        latest_idx = read_msgs[-1][0]
        for i, path in read_msgs:
            if i == latest_idx:
                continue
            content = self.messages[i].get("content") or ""
            if content.startswith("[summary of "):
                continue
            summary = self._read_summaries.get(path)
            if summary:
                self.messages[i]["content"] = (
                    f"[summary of {path}]\n{summary}\n\n"
                    "(call read again on this path to re-fetch the full content)"
                )
            else:
                self.messages[i][
                    "content"
                ] = f"[earlier read of {path} elided — see latest]"

    def _find_read_path(self, tool_msg_idx: int) -> str | None:
        for j in range(tool_msg_idx - 1, -1, -1):
            am = self.messages[j]
            if am.get("role") != "assistant" or not am.get("tool_calls"):
                continue
            for tc in am["tool_calls"]:
                fn = tc.get("function", {})
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                if fn.get("name") in ("read", "read_file"):
                    return args.get("path")
            return None
        return None

    # ==== Tool call parsing ====
    def _parse_inline_tool_call(self, content: str) -> list[dict] | None:
        """Recover a tool call Ollama failed to surface."""
        if not content:
            return None

        m = _INLINE_TOOL_RE.search(content)
        if m:
            try:
                args = json.loads(m.group(2))
            except json.JSONDecodeError:
                return None
            return [{"function": {"name": m.group(1), "arguments": args}}]

        calls: list[dict] = []
        decoder = json.JSONDecoder()
        for am in _INLINE_ARGS_RE.finditer(content):
            brace = content.find("{", am.end())
            if brace == -1:
                continue
            try:
                args, _ = decoder.raw_decode(content, brace)
            except json.JSONDecodeError:
                continue
            if isinstance(args, dict):
                calls.append({"function": {"name": am.group(1), "arguments": args}})
        return calls or None

    # ==== Focus aids and anchor ====
    def _task_goal(self, user_input: str) -> str:
        g = user_input
        if g.startswith("[Focused file:"):
            end = g.find("]\n\n")
            if end != -1:
                g = g[end + 3 :]
        g = " ".join(g.split())
        return g[:240] + ("…" if len(g) > 240 else "")

    def _compact_file_index(self, limit: int = 700) -> str:
        paths = sorted(self._read_summaries.keys())
        if not paths:
            return ""
        out: list[str] = []
        used = 0
        for p in paths:
            piece = (", " if out else "") + p
            if used + len(piece) > limit:
                out.append(", …")
                break
            out.append(piece)
            used += len(piece)
        return "Workspace files: " + "".join(out)

    def _build_anchor(self, goal: str, hop: int, last_mutating: str | None) -> str:
        """Compose the anchor text: goal, budget, last mutation, plan."""
        hops_left = self._max_hops - hop
        lines = [
            f"[Active task] {goal}",
            f"Hops used: {hop}/{self._max_hops}. Call `finish(summary=...)` "
            "when the task is complete or you are blocked, not after the "
            "first step.",
        ]
        if hops_left <= 4:
            lines.append(
                f"⚠ Only {hops_left} tool call(s) left this turn, wrap up now: "
                "do the most important remaining part, then call `finish` "
                "summarizing what you did and what still remains."
            )
        if last_mutating:
            lines.append(f"Last change this turn: {last_mutating}")

        if self._small_model:
            idx = self._compact_file_index()
            if idx:
                lines.append(idx)
        if self._plan:
            lines.append("Your plan (track your own progress; tick off as you go):")
            for i, step in enumerate(self._plan):
                lines.append(f"  {i + 1}. {step}")
        return "\n".join(lines)

    def _refresh_anchor(self, text: str) -> None:
        """Re-pin the task anchor as the final message in the context.
        Small models attend most strongly to the end of the prompt."""
        self._strip_anchor()
        self._anchor = {"role": "system", "content": text}
        self.messages.append(self._anchor)

    def _strip_anchor(self) -> None:
        """Drop the anchor so it never stays in actual history."""
        if self._anchor is not None:
            self.messages = [m for m in self.messages if m is not self._anchor]
            self._anchor = None

    # ==== Main turn ====
    async def turn(self, user_input: str) -> str:
        self.messages.append({"role": "user", "content": user_input})
        self._strip_anchor()
        self._trim_history()
        self.workspace_map()

        goal = self._task_goal(user_input)
        self._plan = None

        recent_call_keys: list[str] = []
        seen_result_hashes: set[str] = set()
        loop_strikes = 0
        tools_disabled = False
        tools_disabled_nudged = False
        used_inline_fallback = False
        empty_stop_retries = 0
        intent_nudge_used = False
        finish_guard_used = False
        productive_calls = 0
        last_mutating_call: str | None = None

        try:
            for hop in range(self._max_hops):
                self._refresh_anchor(self._build_anchor(goal, hop, last_mutating_call))
                if tools_disabled and not tools_disabled_nudged:
                    self.messages.append(
                        {
                            "role": "system",
                            "content": (
                                "You repeated tool calls without making "
                                "progress, so tools are now disabled. Answer "
                                "the user in 1-3 sentences using the tool "
                                "results already in this conversation."
                            ),
                        }
                    )
                    tools_disabled_nudged = True
                self.activity = "model"
                resp = await self.client.chat(
                    self.messages,
                    tools=None if tools_disabled else self._tool_schemas(),
                )
                prompt_eval = int(resp.get("prompt_eval_count", 0) or 0)
                if prompt_eval > 0:
                    self.last_prompt_tokens = prompt_eval
                self.total_tokens += prompt_eval
                self.total_tokens += int(resp.get("eval_count", 0) or 0)
                raw_msg = resp.get("message") or {}
                content = _strip_think(raw_msg.get("content") or "")
                tool_calls = raw_msg.get("tool_calls") or []

                if not tool_calls and not used_inline_fallback and not tools_disabled:
                    parsed = self._parse_inline_tool_call(content)
                    if parsed:
                        tool_calls = parsed
                        used_inline_fallback = True
                        content = ""

                # Capture the numbered plan the first time it appears.
                if self._plan is None and content:
                    self._plan = _parse_plan(content)

                clean_msg: dict = {"role": "assistant", "content": content}
                if tool_calls:
                    clean_msg["tool_calls"] = tool_calls
                self.messages.append(clean_msg)

                if not tool_calls:
                    if not content.strip():
                        # Recovery for small models specific error or it loses its mind.
                        done_reason = resp.get("done_reason") or "unspecified"
                        has_tool_results = any(
                            m.get("role") == "tool" for m in self.messages
                        )
                        if (
                            done_reason == "stop"
                            and empty_stop_retries < MAX_EMPTY_STOP_RETRIES
                            and has_tool_results
                        ):
                            empty_stop_retries += 1
                            if (
                                self.messages
                                and self.messages[-1].get("role") == "assistant"
                            ):
                                self.messages.pop()
                            nudge = (
                                "Your tool calls returned. Answer the user "
                                "now using the tool results above, even if "
                                "you're unsure. Call `finish(summary=...)`."
                                if empty_stop_retries == 1
                                else (
                                    "Last chance: produce a final answer in "
                                    "1-3 sentences using only the tool "
                                    "results above. Call `finish` with that "
                                    "summary. Do not call any other tool."
                                )
                            )
                            self.messages.append({"role": "system", "content": nudge})
                            continue
                        if last_mutating_call:
                            return f"Done. ({last_mutating_call})"
                        eval_count = int(resp.get("eval_count", 0) or 0)
                        raw_content = raw_msg.get("content") or ""
                        had_think = bool(raw_content) and not content
                        reasons = {
                            "length": (
                                f"hit num_predict limit ({self.client.num_predict} tokens) "
                                "before producing visible output. Raise num_predict "
                                "or shorten the prompt"
                            ),
                            "load": "model was still loading; retry the request",
                            "stop": ("model stopped cleanly with no content"),
                        }.get(done_reason, f"done_reason={done_reason!r}")
                        return (
                            f"(model returned an empty response: {reasons}; "
                            f"generated {eval_count} tokens)"
                        )

                    if resp.get("done_reason") == "length":
                        return (
                            content
                            + f"\n\n[…answer truncated: hit num_predict={self.client.num_predict} "
                            'tokens. Raise it with "GREENMELON_NUM_PREDICT=12288" (or higher) '
                            "and ask again.]"
                        )

                    # Intent without action nudge.
                    if (
                        not intent_nudge_used
                        and last_mutating_call is None
                        and INTENT_RE.search(content)
                    ):
                        intent_nudge_used = True
                        self.messages.append(
                            {
                                "role": "system",
                                "content": (
                                    "You announced an action but didn't "
                                    "perform it. Do it now in this turn "
                                    "with tool calls. If you can't, explain "
                                    "why instead of promising."
                                ),
                            }
                        )
                        continue

                    # Code in chat nudge.
                    if (
                        not intent_nudge_used
                        and last_mutating_call is None
                        and CODE_FENCE_RE.search(content)
                        and ACTION_REQUEST_RE.search(user_input)
                    ):
                        intent_nudge_used = True
                        self.messages.append(
                            {
                                "role": "system",
                                "content": (
                                    "You wrote code in chat instead of "
                                    "using a tool. The user asked you to "
                                    "produce or modify a file call "
                                    "`write` (new file) or `edit` "
                                    "(targeted change) now. Read the "
                                    "target file first if you haven't, "
                                    "so the code matches its real API."
                                ),
                            }
                        )
                        continue

                    return content

                for call in tool_calls:
                    fn = call.get("function", {})
                    name = fn.get("name", "")
                    args = fn.get("arguments") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}

                    name, args = normalize_call(name, args)
                    if name == "finish":
                        err = validate_args("finish", args)
                        if err is not None:
                            self.messages.append(
                                {"role": "tool", "content": err, "name": "finish"}
                            )
                            self._notify("Finish", "denied")
                            continue
                        if (
                            not finish_guard_used
                            and productive_calls == 0
                            and ACTION_REQUEST_RE.search(user_input)
                        ):
                            finish_guard_used = True
                            self.messages.append(
                                {
                                    "role": "tool",
                                    "content": (
                                        "You're calling finish without having "
                                        "read or changed anything yet, but the "
                                        "request asks for real work. Inspect "
                                        "the relevant code with `read`/`search` "
                                        "first, then make the change with "
                                        "`write`/`edit`. If you genuinely "
                                        "cannot, finish with a one-line reason "
                                        "why."
                                    ),
                                    "name": "finish",
                                }
                            )
                            self._notify("Finish", "denied")
                            continue
                        self._notify("Finish", "done")
                        summary = (args.get("summary") or "").strip()
                        if not summary and last_mutating_call:
                            summary = f"Done. ({last_mutating_call})"
                        self.messages.append(
                            {
                                "role": "tool",
                                "content": "(turn ended)",
                                "name": "finish",
                            }
                        )
                        return summary or "(no summary provided)"

                    err = validate_args(name, args)
                    if err is not None:
                        self.messages.append(
                            {"role": "tool", "content": err, "name": name or "unknown"}
                        )
                        self._notify(
                            _describe_call(name, args) if name else f"Tool: {name}",
                            "denied",
                        )
                        continue

                    key = name + ":" + json.dumps(args, sort_keys=True)
                    if key in recent_call_keys:
                        loop_strikes += 1
                        if loop_strikes >= LOOP_DISABLE_STRIKES:
                            tools_disabled = True
                        self.messages.append(
                            {
                                "role": "tool",
                                "content": (
                                    f"Loop detected: {name} was already called "
                                    "with these exact arguments this turn. Do "
                                    "not repeat it call `finish` with what "
                                    "you have."
                                ),
                                "name": name,
                            }
                        )
                        recent_call_keys.append(key)
                        if len(recent_call_keys) > MAX_LOOP_WINDOW:
                            recent_call_keys.pop(0)
                        continue
                    recent_call_keys.append(key)
                    if len(recent_call_keys) > MAX_LOOP_WINDOW:
                        recent_call_keys.pop(0)

                    self.activity = f"tool:{name}"
                    desc = _describe_call(name, args)
                    self._notify(desc, "start")
                    result = dispatch(
                        name,
                        args,
                        self.root,
                        self.permission_cb,
                        context={
                            "symbol_index": self._symbol_index,
                            "workspace_cache": self._cache,
                        },
                    )
                    status = "denied" if result == "Denied by user." else "done"
                    self._notify(desc, status)

                    if status == "done" and name in _MUTATING:
                        self._map_dirty = True
                        last_mutating_call = _describe_call(name, args)
                        recent_call_keys.clear()
                        seen_result_hashes.clear()
                        loop_strikes = 0
                        productive_calls += 1
                    elif status == "done" and _looks_like_tool_error(result):
                        if recent_call_keys and recent_call_keys[-1] == key:
                            recent_call_keys.pop()

                    display_result = result
                    if (
                        status == "done"
                        and name not in _MUTATING
                        and not _looks_like_tool_error(result)
                    ):
                        rhash = hashlib.sha1(
                            result.encode("utf-8", "replace")
                        ).hexdigest()
                        if rhash in seen_result_hashes:
                            loop_strikes += 1
                            if loop_strikes >= LOOP_DISABLE_STRIKES:
                                tools_disabled = True
                            display_result = result + (
                                "\n\n[Loop detected: identical to an earlier "
                                "result this turn. Stop gathering and call "
                                "`finish` with what you have.]"
                            )
                        else:
                            loop_strikes = 0
                            productive_calls += 1
                        seen_result_hashes.add(rhash)

                    self.messages.append(
                        {"role": "tool", "content": display_result, "name": name}
                    )
                    if name == "read" and status != "denied":
                        await self._capture_read_summary(args.get("path", ""), result)

            return (
                f"(stopped after {self._max_hops} tool calls without finishing. "
                + (f"Last change: {last_mutating_call}. " if last_mutating_call else "")
                + "Ask me to continue, narrow the request, or raise the budget "
                "with GREENMELON_MAX_HOPS.)"
            )
        finally:
            self.activity = None
            self._strip_anchor()


# ==== Tool error detection ====
_TOOL_ERROR_PREFIXES = (
    "File does not exist",
    "Directory does not exist",
    "Path is a directory",
    "Not a directory",
    "(no symbol",
    "(multiple symbols",
    "No match for find-string",
    "No exact match for find-string",
    "Refused:",
    "error:",
    "Source does not exist",
    "(symbol index points to",
    "Symbol index not yet built",
)


def _looks_like_tool_error(result: str) -> bool:
    if not result:
        return False
    s = result.lstrip()
    return any(s.startswith(p) for p in _TOOL_ERROR_PREFIXES)
