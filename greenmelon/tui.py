"""AAAAAAAAAAAAA
Save me.
Please."""

import asyncio
import curses
import json
import locale
import os
import queue
import re
import threading
import time
from pathlib import Path

from .agent import Agent, MAX_USER_TURNS
from .ollama_client import OllamaClient

locale.setlocale(locale.LC_ALL, "")

# ==== Constants ====
P_ACCENT = 1
P_TEXT = 2
P_USER = 3
P_ERR = 4
P_DIM = 5
P_WARN = 6
P_DIFF_ADD = 7
P_DIFF_REM = 8
P_DIFF_ADD_GUTTER = 9
P_DIFF_REM_GUTTER = 10
P_DIFF_CTX_GUTTER = 11
PAD = 2

MELON_FRAMES = ["◐", "◓", "◑", "◒"]

LAUNCH_LOGO = """
  ░██████                                            ░███     ░███            ░██
 ░██   ░██                                           ░████   ░████            ░██
░██        ░██░████  ░███████   ░███████  ░████████  ░██░██ ░██░██  ░███████  ░██  ░███████  ░████████
░██  █████ ░███     ░██    ░██ ░██    ░██ ░██    ░██ ░██ ░████ ░██ ░██    ░██ ░██ ░██    ░██ ░██    ░██
░██     ██ ░██      ░█████████ ░█████████ ░██    ░██ ░██  ░██  ░██ ░█████████ ░██ ░██    ░██ ░██    ░██
 ░██  ░███ ░██      ░██        ░██        ░██    ░██ ░██       ░██ ░██        ░██ ░██    ░██ ░██    ░██
  ░█████░█ ░██       ░███████   ░███████  ░██    ░██ ░██       ░██  ░███████  ░██  ░███████  ░██    ░██
"""

# Rough estimate from research.
ENERGY_SAVED_WH_PER_TOKEN = 0.005
COMMANDS: list[tuple[str, str]] = [
    ("help", "show available commands"),
    ("usage", "lifetime stats"),
    ("file", "open file picker (also: Tab)"),
    ("map", "show / rebuild the workspace map"),
    ("shell", "toggle the shell tool (on|off)"),
    ("model", "switch model"),
    ("clear", "clear conversation"),
    ("exit", "quit"),
    ("quit", "quit"),
]

STATS_PATH = Path.home() / ".greenmelon" / "stats.json"


# ==== Stats persistence ====
def _load_stats() -> dict:
    try:
        with open(STATS_PATH) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        data = {}
    return {
        "tokens": int(data.get("tokens", 0)),
        "turns": int(data.get("turns", 0)),
        "tools": {str(k): int(v) for k, v in dict(data.get("tools", {})).items()},
        "denied": int(data.get("denied", 0)),
        "uptime_sec": float(data.get("uptime_sec", 0.0)),
        "sessions": int(data.get("sessions", 0)),
    }


def _save_stats(s: dict) -> None:
    try:
        STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATS_PATH.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(s, f)
        os.replace(tmp, STATS_PATH)
    except OSError:
        pass


# ==== Formatting ====
def fmt_energy(tokens: int) -> str:
    wh = tokens * ENERGY_SAVED_WH_PER_TOKEN
    if wh < 1.0:
        return f"{wh * 1000:.0f} mWh"
    if wh < 1000.0:
        return f"{wh:.2f} Wh"
    return f"{wh / 1000:.2f} kWh"


def _fmt_count(n: int) -> str:
    n = int(n)
    if n < 1000:
        return str(n)
    if n < 1_000_000:
        return f"{n / 1000:.1f}k"
    return f"{n / 1_000_000:.2f}M"


def _fmt_duration(secs: float) -> str:
    secs = int(secs)
    days, secs = divmod(secs, 86400)
    hrs, secs = divmod(secs, 3600)
    mins, secs = divmod(secs, 60)
    parts: list[str] = []
    if days:
        parts.append(f"{days}d")
    if hrs or parts:
        parts.append(f"{hrs}h")
    if mins or parts:
        parts.append(f"{mins}m")
    parts.append(f"{secs}s")
    return " ".join(parts)


class TUI:
    def __init__(self, stdscr, model: str, root: Path):
        self.stdscr = stdscr
        self.model = model
        self.root = root
        self.log: list[tuple[str, str]] = []
        self.input_buffer = ""
        self.input_cursor = 0
        self.thinking = False
        self.melon_frame = 0
        self.last_tick = 0.0
        self.turn_start: float | None = None
        self.results: queue.Queue = queue.Queue()
        self.should_quit = False

        self.loop = asyncio.new_event_loop()
        self.loop_thread = threading.Thread(
            target=self._run_loop, name="agent-loop", daemon=True
        )
        self.loop_thread.start()
        self.client = OllamaClient(model=model)
        self.shell_enabled = True
        self.agent = Agent(
            self.client,
            root,
            permission_cb=self._ask_permission,
            notify_cb=self._notify_tool,
            shell_enabled=self.shell_enabled,
            loop=self.loop,
        )
        self.launched = False

        self._perm_lock = threading.Lock()
        self._perm_event = threading.Event()
        self._perm_title: str | None = None
        self._perm_preview: list[tuple[str, str, int | None]] = []
        self._perm_result: bool = False
        self._perm_scroll: int = 0
        self.scroll_offset = 0

        self.session_start = time.monotonic()
        self._last_total_tokens = 0

        self.warmup_phase: str | None = "Starting"
        self.warmup_current: int = 0
        self.warmup_total: int = 0
        self._warmup_thread = threading.Thread(
            target=self._run_warmup, name="agent-warmup", daemon=True
        )
        self._warmup_thread.start()
        self.warmup_active = True

        self.stats = _load_stats()
        self.stats["sessions"] = int(self.stats.get("sessions", 0)) + 1
        _save_stats(self.stats)

        self._modal: str | None = None
        self._usage_scroll: int = 0
        self._fp_dir: Path = root
        self._fp_entries: list[Path] = []
        self._fp_idx: int = 0
        self._fp_offset: int = 0

        self._focused_file: Path | None = None
        self._esc_pending = False
        self.c: dict[str, int] = {
            k: 0
            for k in (
                "accent",
                "text",
                "user",
                "err",
                "dim",
                "warn",
                "diff_add",
                "diff_rem",
                "diff_add_gutter",
                "diff_rem_gutter",
                "diff_ctx_gutter",
            )
        }

    # ==== Background threads ====
    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def _run_warmup(self):
        def cb(phase, current, total):
            self.results.put(("warmup", (phase, current, total)))

        try:
            self.agent.warmup(progress_cb=cb)
        except Exception as e:
            self.results.put(("warmup", (f"warmup failed: {e}", 0, 0)))
            self.results.put(("warmup", (None, 0, 0)))

    def _ask_permission(self, title: str, preview: list[tuple[str, str]]) -> bool:
        with self._perm_lock:
            self._perm_title = title
            self._perm_preview = preview
            self._perm_result = False
            self._perm_scroll = 0
            self._perm_event.clear()
        self._perm_event.wait()
        with self._perm_lock:
            result = self._perm_result
            self._perm_title = None
            self._perm_preview = []
        return result

    def _notify_tool(self, desc: str, status: str):
        if status in ("done", "denied"):
            name = desc.split(" ", 1)[0]
            tools = self.stats.setdefault("tools", {})
            tools[name] = int(tools.get(name, 0)) + 1
            if status == "denied":
                self.stats["denied"] = int(self.stats.get("denied", 0)) + 1
            _save_stats(self.stats)
        self.results.put(("tool", (desc, status)))

    def add(self, role: str, text: str):
        self.log.append((role, text))

    def submit(self, text: str):
        self.thinking = True
        self.stats["turns"] = int(self.stats.get("turns", 0)) + 1
        self._last_total_tokens = self.agent.total_tokens
        _save_stats(self.stats)
        self.melon_frame = 0
        self.turn_start = time.monotonic()
        payload = text
        if self._focused_file is not None:
            try:
                rel = self._focused_file.relative_to(self.root)
            except ValueError:
                rel = self._focused_file
            payload = (
                f"[Focused file: {rel} — read it with `read` if relevant "
                f"to this request.]\n\n{text}"
            )
        fut = asyncio.run_coroutine_threadsafe(self.agent.turn(payload), self.loop)

        def done(f):
            try:
                self.results.put(("ai", f.result()))
            except Exception as e:
                self.results.put(("err", f"{type(e).__name__}: {e}"))

        fut.add_done_callback(done)

    # ==== Colors ====
    def _setup_colors(self):
        curses.start_color()
        try:
            curses.use_default_colors()
            bg = -1
        except curses.error:
            bg = curses.COLOR_BLACK

        hi = curses.COLORS >= 256
        accent = 114 if hi else curses.COLOR_GREEN  # honeydew green
        text = 252 if hi else curses.COLOR_WHITE  # soft foreground
        user = 117 if hi else curses.COLOR_CYAN  # sky blue
        err = 210 if hi else curses.COLOR_RED  # coral
        dim = 244 if hi else curses.COLOR_WHITE  # gray chrome
        warn = 222 if hi else curses.COLOR_YELLOW  # warm amber

        for slot, fg in (
            (P_ACCENT, accent),
            (P_TEXT, text),
            (P_USER, user),
            (P_ERR, err),
            (P_DIM, dim),
            (P_WARN, warn),
        ):
            try:
                curses.init_pair(slot, fg, bg)
            except curses.error:
                curses.init_pair(slot, curses.COLOR_WHITE, bg)
        if hi:
            add_bg, add_fg = 22, 255  # dark green slab, near-white text
            rem_bg, rem_fg = 52, 255  # dark red slab, near-white text
            add_gut_bg, add_gut_fg = 28, 156  # brighter green gutter
            rem_gut_bg, rem_gut_fg = 88, 217  # brighter red gutter
            ctx_gut_bg, ctx_gut_fg = 236, 244  # neutral gutter for context
        else:
            add_bg, add_fg = curses.COLOR_GREEN, curses.COLOR_BLACK
            rem_bg, rem_fg = curses.COLOR_RED, curses.COLOR_BLACK
            add_gut_bg, add_gut_fg = curses.COLOR_GREEN, curses.COLOR_WHITE
            rem_gut_bg, rem_gut_fg = curses.COLOR_RED, curses.COLOR_WHITE
            ctx_gut_bg, ctx_gut_fg = bg, curses.COLOR_WHITE

        for slot, fg, slab_bg in (
            (P_DIFF_ADD, add_fg, add_bg),
            (P_DIFF_REM, rem_fg, rem_bg),
            (P_DIFF_ADD_GUTTER, add_gut_fg, add_gut_bg),
            (P_DIFF_REM_GUTTER, rem_gut_fg, rem_gut_bg),
            (P_DIFF_CTX_GUTTER, ctx_gut_fg, ctx_gut_bg),
        ):
            try:
                curses.init_pair(slot, fg, slab_bg)
            except curses.error:
                curses.init_pair(slot, curses.COLOR_WHITE, bg)

        self.c = {
            "accent": curses.color_pair(P_ACCENT),
            "text": curses.color_pair(P_TEXT),
            "user": curses.color_pair(P_USER),
            "err": curses.color_pair(P_ERR),
            "dim": curses.color_pair(P_DIM),
            "warn": curses.color_pair(P_WARN),
            "diff_add": curses.color_pair(P_DIFF_ADD),
            "diff_rem": curses.color_pair(P_DIFF_REM),
            "diff_add_gutter": curses.color_pair(P_DIFF_ADD_GUTTER),
            "diff_rem_gutter": curses.color_pair(P_DIFF_REM_GUTTER),
            "diff_ctx_gutter": curses.color_pair(P_DIFF_CTX_GUTTER),
        }

    # ==== Text and Markdown ====
    def _wrap(self, text: str, width: int) -> list[str]:
        width = max(1, width)
        lines: list[str] = []
        for paragraph in text.split("\n"):
            if not paragraph:
                lines.append("")
                continue
            while paragraph:
                lines.append(paragraph[:width])
                paragraph = paragraph[width:]
        return lines or [""]

    def _parse_inline(self, text: str) -> list[tuple[str, str | None]]:
        runs: list[tuple[str, str | None]] = []
        buf = ""
        i, n = 0, len(text)

        def flush() -> None:
            nonlocal buf
            if buf:
                runs.append((buf, None))
                buf = ""

        while i < n:
            pair = text[i : i + 2]
            if pair in ("**", "__"):
                close = text.find(pair, i + 2)
                if close > i + 2:
                    flush()
                    runs.append((text[i + 2 : close], "bold"))
                    i = close + 2
                    continue
            ch = text[i]
            if (
                ch in ("*", "_")
                and i + 1 < n
                and not text[i + 1].isspace()
                and not (ch == "_" and i > 0 and text[i - 1].isalnum())
            ):
                close = i
                while True:
                    close = text.find(ch, close + 1)
                    if close == -1:
                        break
                    if text[close - 1].isspace():
                        continue
                    if ch == "_" and close + 1 < n and text[close + 1].isalnum():
                        continue
                    break
                if close > i + 1:
                    flush()
                    runs.append((text[i + 1 : close], "italic"))
                    i = close + 1
                    continue
            if ch == "`":
                close = text.find("`", i + 1)
                if close > i + 1:
                    flush()
                    runs.append((text[i + 1 : close], "code"))
                    i = close + 1
                    continue
            buf += ch
            i += 1

        flush()
        return runs or [("", None)]

    def _style_attr(self, style: str | None, base: int, code: int) -> int:
        if style == "bold":
            return base | curses.A_BOLD
        if style == "italic":
            return base | curses.A_ITALIC
        if style == "code":
            return code
        return base

    def _wrap_segments(self, segments, width: int) -> list[list]:
        width = max(1, width)
        rows: list[list] = [[]]
        col = 0
        for text, attr in segments:
            while text:
                if col >= width:
                    rows.append([])
                    col = 0
                take = width - col
                rows[-1].append((text[:take], attr))
                col += min(take, len(text))
                text = text[take:]
        return rows

    def _render_md_line(self, line: str, width: int, body: int) -> list[list]:
        c = self.c
        code = c["warn"]
        m = re.match(r"(#{1,6})[ \t]+(.*)$", line)
        if m:
            level = len(m.group(1))
            if level == 1:
                head = c["accent"] | curses.A_BOLD | curses.A_UNDERLINE
            elif level == 2:
                head = c["accent"] | curses.A_BOLD
            else:
                head = c["text"] | curses.A_BOLD
            segs = [
                (t, self._style_attr(s, head, head))
                for t, s in self._parse_inline(m.group(2).rstrip())
            ]
            return self._wrap_segments(segs, width)

        m = re.match(r"([ \t]*)([-*+])[ \t]+(.*)$", line)
        if m:
            indent = len(m.group(1).expandtabs(2))
            segs = [
                (t, self._style_attr(s, body, code))
                for t, s in self._parse_inline(m.group(3))
            ]
            wrapped = self._wrap_segments(segs, max(1, width - indent - 2))
            rows: list[list] = []
            for k, row in enumerate(wrapped):
                lead = (
                    " " * indent + ("• " if k == 0 else "  "),
                    c["accent"] if k == 0 else c["text"],
                )
                rows.append([lead] + row)
            return rows
        segs = [
            (t, self._style_attr(s, body, code)) for t, s in self._parse_inline(line)
        ]
        return self._wrap_segments(segs, width)

    def _render_markdown(self, text: str, width: int, body: int) -> list[list]:
        c = self.c
        rail = "  │ "
        rail_attr = c["dim"]
        code_attr = c["warn"]
        lang_attr = c["dim"] | curses.A_BOLD
        code_w = max(1, width - len(rail))

        rows: list[list] = []
        in_code = False
        for line in text.split("\n"):
            m = re.match(r"^\s*```\s*([\w+#.-]*)\s*$", line)
            if m:
                if not in_code:
                    in_code = True
                    lang = m.group(1)
                    if lang:
                        rows.append([("    " + lang, lang_attr)])
                else:
                    in_code = False
                continue
            if in_code:
                for seg in self._wrap(line, code_w):
                    rows.append([(rail, rail_attr), (seg, code_attr)])
            else:
                rows.extend(self._render_md_line(line, width, body))
        return rows

    # ==== Drawing ====
    def _addstr(self, y: int, x: int, s: str, attr: int = 0):
        if y < 0 or x < 0 or not s:
            return
        try:
            self.stdscr.addstr(y, x, s, attr)
        except curses.error:
            pass

    def _draw_segments(self, y: int, x: int, segments, max_x: int):
        cx = x
        for s, attr in segments:
            if cx >= max_x or not s:
                continue
            s = s[: max_x - cx]
            self._addstr(y, cx, s, attr)
            cx += len(s)

    def _tick_spinner(self):
        now = time.monotonic()
        if now - self.last_tick > 0.1:
            self.melon_frame = (self.melon_frame + 1) % len(MELON_FRAMES)
            self.last_tick = now

    def _short_path(self, p: Path) -> str:
        s = str(p)
        home = str(Path.home())
        if s == home:
            return "~"
        if s.startswith(home + os.sep):
            return "~" + s[len(home) :]
        return s

    def _visual_layout(self, avail: int) -> tuple[list[str], int, int]:
        avail = max(1, avail)
        rows: list[str] = []
        line = ""
        cur_row = cur_col = 0
        for idx, ch in enumerate(self.input_buffer):
            if idx == self.input_cursor:
                cur_row, cur_col = len(rows), len(line)
            if ch == "\n":
                rows.append(line)
                line = ""
            else:
                line += ch
                if len(line) >= avail:
                    rows.append(line)
                    line = ""
        if self.input_cursor >= len(self.input_buffer):
            cur_row, cur_col = len(rows), len(line)
        rows.append(line)
        return rows, cur_row, cur_col

    def _input_visible(self, avail: int, rows: int):
        lines, cur_row, cur_col = self._visual_layout(avail)
        start = max(0, len(lines) - rows)
        if cur_row < start:
            start = cur_row
        elif cur_row >= start + rows:
            start = cur_row - rows + 1
        visible = lines[start : start + rows]
        while len(visible) < rows:
            visible.append("")
        return visible, cur_row - start, cur_col

    def _autocomplete_matches(self) -> list[tuple[str, str]]:
        buf = self.input_buffer
        if not buf.startswith("/") or " " in buf:
            return []
        prefix = buf[1:].lower()
        return [(n, d) for n, d in COMMANDS if n.startswith(prefix)]

    def _action_label(self) -> str:
        if not self.thinking:
            return "ready"
        activity = getattr(self.agent, "activity", None)
        if activity is None:
            return "preparing"
        if activity == "model":
            return "thinking"
        if activity.startswith("tool:"):
            return f"running {activity.split(':', 1)[1]}"
        return activity

    def _metrics(self, h: int, w: int) -> dict:
        prompt = "› "
        bw = max(10, w - 2 * PAD)
        avail = max(1, bw - 4 - len(prompt))
        in_lines, cur_row, _ = self._visual_layout(avail)
        cap = max(1, h // 4)
        input_h = max(1, min(max(len(in_lines), cur_row + 1), cap))

        box_bottom_y = h - 1
        box_top_y = box_bottom_y - input_h - 1
        matches = self._autocomplete_matches()
        suggestion_rows = max(0, min(len(matches), 6))
        suggestion_top_y = box_top_y - suggestion_rows
        status_y = suggestion_top_y - 1
        log_top = 3
        log_bottom = max(log_top, status_y - 1)
        return {
            "prompt": prompt,
            "avail": avail,
            "input_h": input_h,
            "box_top_y": box_top_y,
            "box_bottom_y": box_bottom_y,
            "matches": matches,
            "suggestion_rows": suggestion_rows,
            "suggestion_top_y": suggestion_top_y,
            "status_y": status_y,
            "log_top": log_top,
            "log_bottom": log_bottom,
        }

    def _draw_frame(self, y0, x0, bw, bh, title, color):
        inner = "─" * (bw - 2)
        if title:
            seg = f"─ {title} "
            if len(seg) > bw - 3:
                seg = seg[: bw - 4] + " "
            inner = seg + "─" * max(0, bw - 2 - len(seg))
        self._addstr(y0, x0, "╭" + inner + "╮", color)
        blank = "│" + " " * (bw - 2) + "│"
        for i in range(1, bh - 1):
            self._addstr(y0 + i, x0, blank, color)
        self._addstr(y0 + bh - 1, x0, "╰" + "─" * (bw - 2) + "╯", color)
        if title:
            self._addstr(y0, x0 + 3, title, color | curses.A_BOLD)
        return y0 + 1, x0 + 2, bw - 4, bh - 2

    def _draw_header(self, w: int):
        c = self.c
        name = "GreenMelon"
        self._addstr(0, PAD, "●", c["accent"] | curses.A_BOLD)
        self._addstr(0, PAD + 2, name, c["accent"] | curses.A_BOLD)

        parts = [
            self.model,
            self._short_path(self.root),
            f"shell {'on' if self.shell_enabled else 'off'}",
        ]
        if self._focused_file is not None:
            try:
                rel = str(self._focused_file.relative_to(self.root))
            except ValueError:
                rel = self._focused_file.name
            parts.append(f"focus {rel}")
        meta = "   ·   ".join(parts)

        name_end = PAD + 2 + len(name)
        avail = w - PAD - name_end - 3
        if avail > 4:
            if len(meta) > avail:
                meta = "…" + meta[-(avail - 1) :]
            self._addstr(0, w - PAD - len(meta), meta, c["dim"])
        self._addstr(1, PAD, "─" * max(0, w - 2 * PAD), c["dim"])

    def _render_log(self, cw: int) -> list[list]:
        c = self.c
        rows: list[list] = []
        body_w = max(1, cw - 2)
        tool_w = max(1, cw - 4)
        role_meta = {
            "user": ("You", c["user"]),
            "ai": ("GreenMelon", c["accent"]),
            "err": ("Error", c["err"]),
        }
        prev: str | None = None
        for role, text in self.log:
            if role == "tool":
                if prev is not None and prev != "tool":
                    rows.append([])
                glyph = text[:1] if text else "·"
                rest = text[2:] if len(text) > 2 else text
                gcol = {"✓": c["accent"], "✗": c["err"], "⋯": c["warn"]}.get(
                    glyph, c["dim"]
                )
                for i, segs in enumerate(self._render_markdown(rest, tool_w, c["dim"])):
                    if i == 0:
                        rows.append([("  ", 0), (glyph + " ", gcol), *segs])
                    else:
                        rows.append([("    ", 0), *segs])
            else:
                label, rcol = role_meta.get(role, (role, c["text"]))
                if rows:
                    rows.append([])
                rows.append([("▌ ", rcol), (label, rcol | curses.A_BOLD)])
                body_col = c["err"] if role == "err" else c["text"]
                if role == "ai":
                    for segs in self._render_markdown(text, body_w, body_col):
                        rows.append([("▌ ", rcol), *segs])
                else:
                    for seg in self._wrap(text, body_w):
                        rows.append([("▌ ", rcol), (seg, body_col)])
            prev = role
        return rows

    def _draw_log(self, w: int, m: dict):
        log_top = m["log_top"]
        log_h = m["log_bottom"] - log_top
        if log_h <= 0:
            return
        rendered = self._render_log(w - 2 * PAD)
        max_off = max(0, len(rendered) - log_h)
        self.scroll_offset = min(self.scroll_offset, max_off)
        end = len(rendered) - self.scroll_offset
        start = max(0, end - log_h)
        for i, segs in enumerate(rendered[start:end]):
            if segs:
                self._draw_segments(log_top + i, PAD, segs, w - PAD)
        if self.scroll_offset > 0:
            mark = f" ↑ {self.scroll_offset} more "
            self._addstr(
                log_top,
                max(PAD, w - PAD - len(mark)),
                mark,
                self.c["warn"] | curses.A_BOLD,
            )

    def _draw_status(self, w: int, m: dict):
        y = m["status_y"]
        if y < 1:
            return
        c = self.c
        if self.thinking or self.warmup_phase is not None:
            self._tick_spinner()
        spin = MELON_FRAMES[self.melon_frame]

        if self.warmup_phase is not None:
            txt = self.warmup_phase
            if self.warmup_total > 0:
                txt += f"  {self.warmup_current}/{self.warmup_total}"
            left = [(spin + " ", c["accent"] | curses.A_BOLD), (txt, c["dim"])]
        elif self.thinking:
            elapsed = ""
            if self.turn_start is not None:
                elapsed = f"   ●   {time.monotonic() - self.turn_start:.1f}s"
            left = [
                (spin + " ", c["accent"] | curses.A_BOLD),
                (self._action_label(), c["warn"] | curses.A_BOLD),
                (elapsed, c["dim"]),
            ]
        else:
            left = [("● ", c["accent"]), ("ready", c["dim"])]
        self._draw_segments(y, PAD, left, w - PAD)

        tokens = self.agent.total_tokens
        ctx_used = self.agent.last_prompt_tokens
        num_ctx = self.client.num_ctx
        ctx_pct = (ctx_used * 100 // num_ctx) if num_ctx else 0
        right = (
            f"ctx {ctx_pct}%   ●   {_fmt_count(tokens)} tokens"
            f"   ●   {fmt_energy(tokens)} saved"
        )
        rx = w - PAD - len(right)
        if rx > PAD + 12:
            self._draw_segments(y, rx, [(right, c["dim"])], w - PAD)

    def _draw_autocomplete(self, w: int, m: dict):
        rows = m["suggestion_rows"]
        top = m["suggestion_top_y"]
        matches = m["matches"]
        if rows <= 0 or top < 1:
            return
        c = self.c
        for i in range(rows):
            name, desc = matches[i]
            segs = [
                ("› ", c["dim"]),
                ("/" + name, c["accent"] | curses.A_BOLD),
                ("   " + desc, c["dim"]),
            ]
            self._draw_segments(top + i, PAD, segs, w - PAD)
        hint = "Tab ⇥"
        self._addstr(top, max(PAD, w - PAD - len(hint)), hint, c["dim"] | curses.A_BOLD)

    def _draw_input(self, h: int, w: int, m: dict):
        y_top = m["box_top_y"]
        y_bot = m["box_bottom_y"]
        if y_top < 1:
            return
        c = self.c
        x0 = PAD
        bw = w - 2 * PAD
        border = c["dim"]
        self._addstr(y_top, x0, "╭" + "─" * (bw - 2) + "╮", border)
        self._addstr(y_bot, x0, "╰" + "─" * (bw - 2) + "╯", border)
        for y in range(y_top + 1, y_bot):
            self._addstr(y, x0, "│", border)
            self._addstr(y, x0 + bw - 1, "│", border)

        prompt = m["prompt"]
        avail = m["avail"]
        input_h = m["input_h"]
        visible, cur_row, cur_col = self._input_visible(avail, input_h)
        text_x = x0 + 2

        for i in range(input_h):
            y = y_top + 1 + i
            if i == 0:
                self._addstr(y, text_x, prompt, c["accent"] | curses.A_BOLD)
            self._addstr(y, text_x + len(prompt), visible[i][:avail], c["text"])

        if not self.input_buffer:
            ph = "Message GreenMelon…    —    Tab for files, / for commands"
            self._addstr(y_top + 1, text_x + len(prompt), ph[:avail], c["dim"])

        try:
            cy = y_top + 1 + cur_row
            cx = text_x + len(prompt) + cur_col
            self.stdscr.move(cy, min(cx, x0 + bw - 2))
        except curses.error:
            pass

    def _draw_launch_progress(self, y: int, w: int):
        c = self.c
        self._tick_spinner()
        bar_w = min(46, max(16, w - 28))
        total = self.warmup_total
        pct = min(1.0, self.warmup_current / total) if total > 0 else 0.0
        filled = int(bar_w * pct)
        phase = self.warmup_phase or ""
        count = f"  {self.warmup_current}/{total}" if total > 0 else ""
        segs = [
            (MELON_FRAMES[self.melon_frame] + "  ", c["accent"] | curses.A_BOLD),
            (phase + "  ", c["dim"]),
            ("━" * filled, c["accent"]),
            ("─" * (bar_w - filled), c["dim"]),
            (count, c["dim"]),
        ]
        total_len = 3 + len(phase) + 2 + bar_w + len(count)
        self._draw_segments(y, max(0, (w - total_len) // 2), segs, w)

    def _draw_launch(self, h: int, w: int):
        c = self.c
        logo = LAUNCH_LOGO.strip("\n").splitlines() or [""]
        logo_w = max((len(line) for line in logo), default=0)

        box_w = min(74, max(34, w - 8))
        prompt = "› "
        avail = max(1, box_w - 4 - len(prompt))
        all_lines, _, _ = self._visual_layout(avail)
        content_h = max(1, min(len(all_lines), max(3, h // 4)))
        lines, cur_row, cur_col = self._input_visible(avail, content_h)
        box_h = content_h + 2
        block_h = len(logo) + 4 + box_h + 1
        start_y = max(0, (h - block_h) // 2)

        for i, line in enumerate(logo):
            self._addstr(
                start_y + i,
                max(0, (w - logo_w) // 2),
                line[:w],
                c["accent"] | curses.A_BOLD,
            )

        prog_y = start_y + len(logo) + 1
        if self.warmup_phase is not None:
            self._draw_launch_progress(prog_y, w)
        else:
            tag = "A Tool That Cares  •  By Lila Ozerdem"
            self._addstr(
                prog_y,
                max(0, (w - len(tag)) // 2),
                tag[:w],
                c["accent"] | curses.A_DIM | curses.A_ITALIC,
            )

        box_y = prog_y + 2
        if box_y + box_h + 2 >= h:
            box_y = max(0, h - box_h - 3)
        box_x = max(0, (w - box_w) // 2)
        border = c["dim"]
        self._addstr(box_y, box_x, "╭" + "─" * (box_w - 2) + "╮", border)
        for i in range(content_h):
            self._addstr(box_y + 1 + i, box_x, "│" + " " * (box_w - 2) + "│", border)
        self._addstr(box_y + box_h - 1, box_x, "╰" + "─" * (box_w - 2) + "╯", border)

        text_x = box_x + 2
        self._addstr(box_y + 1, text_x, prompt, c["accent"] | curses.A_BOLD)
        for i, line in enumerate(lines):
            self._addstr(box_y + 1 + i, text_x + len(prompt), line[:avail], c["text"])
        if not self.input_buffer:
            ph = "Describe what you want to build, fix, or explain…"
            self._addstr(box_y + 1, text_x + len(prompt), ph[:avail], c["dim"])

        hint_y = box_y + box_h + 1
        hint = "Tab open files     ●     / commands     ●     Enter send"
        self._addstr(hint_y, max(0, (w - len(hint)) // 2), hint[:w], c["dim"])

        matches = self._autocomplete_matches()
        if matches:
            sug_top = hint_y + 2
            rows = min(len(matches), 6, max(0, h - sug_top - 1))
            for i in range(rows):
                name, desc = matches[i]
                segs = [
                    ("› ", c["dim"]),
                    ("/" + name, c["accent"] | curses.A_BOLD),
                    ("   " + desc, c["dim"]),
                ]
                width = 2 + 1 + len(name) + 3 + len(desc)
                self._draw_segments(sug_top + i, max(0, (w - width) // 2), segs, w)

        try:
            self.stdscr.move(box_y + 1 + cur_row, text_x + len(prompt) + cur_col)
        except curses.error:
            pass

    def _draw_warmup(self, h: int, w: int):
        c = self.c
        logo = LAUNCH_LOGO.strip("\n").splitlines() or [""]
        logo_w = max((len(line) for line in logo), default=0)
        block_h = len(logo) + 4
        start_y = max(0, (h - block_h) // 2)

        for i, line in enumerate(logo):
            self._addstr(
                start_y + i,
                max(0, (w - logo_w) // 2),
                line[:w],
                c["accent"] | curses.A_BOLD,
            )

        prog_y = start_y + len(logo) + 1
        self._draw_launch_progress(prog_y, w)

        hint = "Building your workspace index, input is locked until it's ready."
        self._addstr(prog_y + 2, max(0, (w - len(hint)) // 2), hint[:w], c["dim"])

    def _draw_permission_modal(self, h: int, w: int):
        with self._perm_lock:
            title = self._perm_title
            preview = list(self._perm_preview)
            scroll = self._perm_scroll
        if title is None:
            return
        c = self.c
        bw = max(44, min(w - 4, 108))
        bh = max(12, min(h - 4, len(preview) + 9))
        y0 = max(1, (h - bh) // 2)
        x0 = max(0, (w - bw) // 2)
        iy, ix, iw, ih = self._draw_frame(
            y0, x0, bw, bh, "Permission required", c["warn"]
        )

        viewport = max(1, ih - 4)
        max_scroll = max(0, len(preview) - viewport)
        scroll = max(0, min(scroll, max_scroll))
        with self._perm_lock:
            self._perm_scroll = scroll

        self._addstr(iy, ix, title[:iw], c["text"] | curses.A_BOLD)
        if len(preview) > viewport:
            pos = (
                f"[{scroll + 1}–{min(scroll + viewport, len(preview))}"
                f"/{len(preview)}]"
            )
            self._addstr(iy, ix + iw - len(pos), pos, c["dim"])

        max_lineno = max((n for _, _, n in preview if isinstance(n, int)), default=0)
        gutter_w = max(4, len(str(max_lineno)) + 2)
        marker_w = 2
        text_w = max(1, iw - gutter_w - marker_w)

        diff_top = iy + 2
        for i, item in enumerate(preview[scroll : scroll + viewport]):
            kind, line, lineno = item
            row = diff_top + i
            if kind == "h":
                header = line[:iw].ljust(iw)
                self._addstr(row, ix, header, c["warn"] | curses.A_BOLD)
                continue
            if kind == " " and line.strip() == "…":
                rule = "┄" * iw
                self._addstr(row, ix, rule, c["dim"])
                continue

            if kind == "+":
                gutter_attr = c["diff_add_gutter"] | curses.A_BOLD
                slab_attr = c["diff_add"]
                marker = "+ "
            elif kind == "-":
                gutter_attr = c["diff_rem_gutter"] | curses.A_BOLD
                slab_attr = c["diff_rem"]
                marker = "- "
            else:
                gutter_attr = c["diff_ctx_gutter"]
                slab_attr = c["dim"]
                marker = "  "

            gutter = (str(lineno) if lineno is not None else "·").rjust(
                gutter_w - 1
            ) + " "
            body = (marker + line)[:text_w].ljust(text_w)
            self._addstr(row, ix, gutter, gutter_attr)
            self._addstr(row, ix + gutter_w, body, slab_attr)

        if scroll > 0:
            self._addstr(diff_top, ix + iw - 1, "▲", c["warn"] | curses.A_BOLD)
        if scroll < max_scroll:
            self._addstr(
                diff_top + viewport - 1, ix + iw - 1, "▼", c["warn"] | curses.A_BOLD
            )

        footer = "[y] allow    [n] deny    ↑↓ scroll    PgUp/PgDn    Home/End"
        self._addstr(iy + ih - 1, ix, footer[:iw], c["dim"] | curses.A_BOLD)

    def _draw_usage_modal(self, h: int, w: int):
        c = self.c
        s = self.stats
        lifetime_uptime = float(s.get("uptime_sec", 0.0)) + (
            time.monotonic() - self.session_start
        )
        tools = s.get("tools", {})
        tool_lines = [
            f"{name:>12}   ×{count}"
            for name, count in sorted(tools.items(), key=lambda kv: -kv[1])
        ] or ["(no tools called yet)"]

        tokens = int(s.get("tokens", 0))
        turns = int(s.get("turns", 0))
        sessions = int(s.get("sessions", 0))
        denied = int(s.get("denied", 0))

        lines: list[tuple[str, str]] = [
            ("h", "Lifetime"),
            (" ", f"Sessions          {sessions}"),
            (" ", f"Total uptime      {_fmt_duration(lifetime_uptime)}"),
            (" ", f"User turns        {turns}"),
            (" ", ""),
            ("h", "Tokens & energy"),
            (" ", f"Total tokens      {tokens}"),
            (" ", f"Energy saved      {fmt_energy(tokens)}"),
            (" ", f"Per-turn average  {tokens // max(1, turns)} tokens"),
            (" ", ""),
            ("h", "Tool calls"),
        ]
        lines += [(" ", tl) for tl in tool_lines]
        if denied:
            lines.append((" ", f"Denied            {denied}"))
        lines += [
            (" ", ""),
            ("h", "This session"),
            (" ", f"Model             {self.model}"),
            (" ", f"Workspace         {self._short_path(self.root)}"),
            (
                " ",
                f"Context window    {self.agent.last_prompt_tokens}"
                f"/{self.client.num_ctx}",
            ),
            (" ", f"Trim cap          {MAX_USER_TURNS} user turns"),
        ]

        longest = max(len(t) for _, t in lines)
        bw = min(max(56, longest + 10), max(40, w - 6))
        bh = min(len(lines) + 5, max(12, h - 4))
        y0 = max(1, (h - bh) // 2)
        x0 = max(0, (w - bw) // 2)
        iy, ix, iw, ih = self._draw_frame(y0, x0, bw, bh, "Usage", c["accent"])

        viewport = max(1, ih - 2)
        scroll = max(0, min(self._usage_scroll, max(0, len(lines) - viewport)))
        self._usage_scroll = scroll
        for i, (kind, text) in enumerate(lines[scroll : scroll + viewport]):
            row = iy + i
            if kind == "h":
                self._draw_segments(
                    row,
                    ix,
                    [("▌ ", c["accent"]), (text, c["warn"] | curses.A_BOLD)],
                    ix + iw,
                )
            elif text:
                self._addstr(row, ix + 2, text[: iw - 2], c["text"])
        self._addstr(
            iy + ih - 1, ix, "↑/↓ scroll · any other key closes"[:iw], c["dim"]
        )

    def _draw_file_picker(self, h: int, w: int):
        c = self.c
        try:
            rel_dir = self._fp_dir.relative_to(self.root)
            rel = "." if str(rel_dir) == "." else f"./{rel_dir}"
        except ValueError:
            rel = str(self._fp_dir)

        bw = max(46, min(w - 6, 96))
        bh = max(14, min(h - 4, len(self._fp_entries) + 8))
        y0 = max(1, (h - bh) // 2)
        x0 = max(0, (w - bw) // 2)
        iy, ix, iw, ih = self._draw_frame(y0, x0, bw, bh, f"Files · {rel}", c["accent"])

        viewport = max(1, ih - 3)
        if self._fp_idx < self._fp_offset:
            self._fp_offset = self._fp_idx
        if self._fp_idx >= self._fp_offset + viewport:
            self._fp_offset = self._fp_idx - viewport + 1

        window = self._fp_entries[self._fp_offset : self._fp_offset + viewport]
        for i, p in enumerate(window):
            row = iy + i
            idx = self._fp_offset + i
            sel = idx == self._fp_idx
            is_dir = p.is_dir()
            is_parent = p == self._fp_dir.parent
            focused = p == self._focused_file

            bar = ("▌ ", c["accent"]) if sel else ("  ", 0)
            if is_parent:
                icon, name, ncol = ("↑ ", "..", c["dim"])
            elif is_dir:
                icon, name, ncol = ("› ", p.name + "/", c["user"])
            else:
                icon, name, ncol = ("  ", p.name, c["text"])
            if sel:
                ncol = c["accent"] | curses.A_BOLD
            segs = [bar, (icon, c["dim"]), (name, ncol)]
            if focused:
                segs.append(("  ◆", c["accent"]))
            self._draw_segments(row, ix, segs, ix + iw)

        if self._focused_file is not None:
            try:
                fstr = str(self._focused_file.relative_to(self.root))
            except ValueError:
                fstr = self._focused_file.name
            focus = f"◆ Focused: {fstr}"
            fcol = c["accent"] | curses.A_BOLD
        else:
            focus = "◇ No file focused"
            fcol = c["dim"]
        self._addstr(iy + ih - 2, ix, focus[:iw], fcol)
        footer = "Enter open/focus   ·   x clear   ·   " "Backspace up   ·   Esc close"
        self._addstr(iy + ih - 1, ix, footer[:iw], c["dim"])

    def draw(self):
        self.stdscr.erase()
        h, w = self.stdscr.getmaxyx()
        if h < 8 or w < 36:
            self._addstr(0, 0, "Terminal too small!", self.c["dim"])
            self.stdscr.refresh()
            return
        if self.warmup_active:
            try:
                curses.curs_set(0)
            except curses.error:
                pass
            self._draw_warmup(h, w)
            self.stdscr.refresh()
            return
        try:
            curses.curs_set(1)
        except curses.error:
            pass
        if not self.launched:
            self._draw_launch(h, w)
            self.stdscr.refresh()
            return
        m = self._metrics(h, w)
        self._draw_header(w)
        self._draw_log(w, m)
        self._draw_status(w, m)
        if m["suggestion_rows"]:
            self._draw_autocomplete(w, m)
        self._draw_input(h, w, m)
        if self._perm_title is not None:
            self._draw_permission_modal(h, w)
        elif self._modal == "usage":
            self._draw_usage_modal(h, w)
        elif self._modal == "file":
            self._draw_file_picker(h, w)
        self.stdscr.refresh()

    # ==== Input handling ====
    def _handle_usage_key(self, ch: int):
        if ch in (curses.KEY_UP, ord("k")):
            self._usage_scroll = max(0, self._usage_scroll - 1)
        elif ch in (curses.KEY_DOWN, ord("j")):
            self._usage_scroll += 1
        elif ch == curses.KEY_PPAGE:
            self._usage_scroll = max(0, self._usage_scroll - 5)
        elif ch == curses.KEY_NPAGE:
            self._usage_scroll += 5
        elif ch != -1:
            self._modal = None

    def _handle_file_key(self, ch: int):
        if ch in (27, 3, 9):
            self._modal = None
            return
        if ch in (curses.KEY_UP, ord("k")):
            self._fp_idx = max(0, self._fp_idx - 1)
            return
        if ch in (curses.KEY_DOWN, ord("j")):
            self._fp_idx = min(len(self._fp_entries) - 1, self._fp_idx + 1)
            return
        if ch == curses.KEY_PPAGE:
            self._fp_idx = max(0, self._fp_idx - 10)
            return
        if ch == curses.KEY_NPAGE:
            self._fp_idx = min(len(self._fp_entries) - 1, self._fp_idx + 10)
            return
        if ch in (curses.KEY_BACKSPACE, 127, 8):
            try:
                if self._fp_dir != self.root and self.root in self._fp_dir.parents:
                    self._fp_dir = self._fp_dir.parent
                    self._fp_load_entries()
            except Exception:
                pass
            return
        if ch in (ord("x"), ord("X")):
            self._focused_file = None
            self._modal = None
            return
        if not self._fp_entries:
            return
        current = self._fp_entries[self._fp_idx]
        if ch in (10, 13):
            if current.is_dir():
                self._fp_dir = current.resolve()
                self._fp_load_entries()
                return
            if self._focused_file == current:
                self._focused_file = None
            else:
                self._focused_file = current
            self._modal = None
            return

    def handle_key(self, ch: int, literal_newline: bool = False):
        if self.warmup_active:
            if ch == 3:
                self.should_quit = True
            return
        if self._modal == "usage":
            self._handle_usage_key(ch)
            return
        if self._modal == "file":
            self._handle_file_key(ch)
            return
        if self._perm_title is not None:
            if ch in (ord("y"), ord("Y")):
                with self._perm_lock:
                    self._perm_result = True
                self._perm_event.set()
            elif ch in (ord("n"), ord("N"), 27, 3):
                with self._perm_lock:
                    self._perm_result = False
                self._perm_event.set()
            elif ch in (curses.KEY_UP, ord("k")):
                with self._perm_lock:
                    self._perm_scroll = max(0, self._perm_scroll - 1)
            elif ch in (curses.KEY_DOWN, ord("j")):
                with self._perm_lock:
                    self._perm_scroll += 1
            elif ch == curses.KEY_PPAGE:
                with self._perm_lock:
                    self._perm_scroll = max(0, self._perm_scroll - 10)
            elif ch == curses.KEY_NPAGE:
                with self._perm_lock:
                    self._perm_scroll += 10
            elif ch == curses.KEY_HOME:
                with self._perm_lock:
                    self._perm_scroll = 0
            elif ch == curses.KEY_END:
                with self._perm_lock:
                    self._perm_scroll = 10**9
            return

        if ch == curses.KEY_PPAGE:
            self.scroll_offset += 5
            return
        if ch == curses.KEY_NPAGE:
            self.scroll_offset = max(0, self.scroll_offset - 5)
            return
        if ch == curses.KEY_UP:
            self.scroll_offset += 1
            return
        if ch == curses.KEY_DOWN:
            self.scroll_offset = max(0, self.scroll_offset - 1)
            return

        if ch == curses.KEY_LEFT:
            self.input_cursor = max(0, self.input_cursor - 1)
            return
        if ch == curses.KEY_RIGHT:
            self.input_cursor = min(len(self.input_buffer), self.input_cursor + 1)
            return
        if ch == curses.KEY_HOME:
            self.input_cursor = 0
            return
        if ch == curses.KEY_END:
            self.input_cursor = len(self.input_buffer)
            return
        if ch == curses.KEY_DC:
            if self.input_cursor < len(self.input_buffer):
                self.input_buffer = (
                    self.input_buffer[: self.input_cursor]
                    + self.input_buffer[self.input_cursor + 1 :]
                )
            return

        if ch == 9:
            if self.input_buffer.startswith("/"):
                self._autocomplete_complete()
            else:
                self._open_file_picker()
            return

        if ch in (curses.KEY_BACKSPACE, 127, 8):
            if self._esc_pending:
                self._delete_word_back()
            elif self.input_cursor > 0:
                self.input_buffer = (
                    self.input_buffer[: self.input_cursor - 1]
                    + self.input_buffer[self.input_cursor :]
                )
                self.input_cursor -= 1
            self._esc_pending = False
        elif ch == 23:
            self._delete_word_back()
            self._esc_pending = False
        elif ch == 21:
            self.input_buffer = ""
            self.input_cursor = 0
            self._esc_pending = False
        elif ch == 27:
            self._esc_pending = True
        elif ch in (10, 13):
            self._esc_pending = False
            if literal_newline:
                self._insert_text("\n")
                return
            if self.thinking:
                return
            text = self.input_buffer.strip()
            self.input_buffer = ""
            self.input_cursor = 0
            if not text:
                return
            if text.startswith("/"):
                self._run_command(text)
                return
            if not self.launched:
                self.launched = True
            self.scroll_offset = 0
            self.add("user", text)
            self.submit(text)
        elif ch == 3:
            self.should_quit = True
        elif 32 <= ch < 127:
            self._insert_text(chr(ch))
        else:
            self._esc_pending = False

    def _insert_text(self, text: str):
        self.input_buffer = (
            self.input_buffer[: self.input_cursor]
            + text
            + self.input_buffer[self.input_cursor :]
        )
        self.input_cursor += len(text)
        self._esc_pending = False

    @staticmethod
    def _normalize_burst(keys: list[int]) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(keys):
            if keys[i] == 13:
                out.append(10)
                if i + 1 < len(keys) and keys[i + 1] == 10:
                    i += 1
            else:
                out.append(keys[i])
            i += 1
        return out

    def _dispatch_keys(self, keys: list[int]):
        keys = self._normalize_burst(keys)
        is_paste = any(k == 10 for k in keys[:-1])
        last = len(keys) - 1
        for i, ch in enumerate(keys):
            literal = ch == 10 and (is_paste or i < last)
            self.handle_key(ch, literal_newline=literal)

    def _autocomplete_complete(self):
        matches = self._autocomplete_matches()
        if not matches:
            return
        names = [m[0] for m in matches]
        if len(matches) == 1:
            self.input_buffer = f"/{names[0]} "
        else:
            prefix = os.path.commonprefix(names)
            new_buf = f"/{prefix}"
            if len(new_buf) <= len(self.input_buffer):
                return
            self.input_buffer = new_buf
        self.input_cursor = len(self.input_buffer)

    def _delete_word_back(self):
        buf = self.input_buffer
        i = self.input_cursor
        j = i
        while j > 0 and buf[j - 1].isspace():
            j -= 1
        while j > 0 and not buf[j - 1].isspace():
            j -= 1
        self.input_buffer = buf[:j] + buf[i:]
        self.input_cursor = j

    def _open_file_picker(self):
        if not self.launched:
            self.launched = True
            self.scroll_offset = 0
        self._modal = "file"
        self._fp_dir = self.root
        self._fp_idx = 0
        self._fp_offset = 0
        self._fp_load_entries()

    def _fp_load_entries(self):
        try:
            entries = sorted(
                self._fp_dir.iterdir(),
                key=lambda p: (not p.is_dir(), p.name.lower()),
            )
            entries = [p for p in entries if not p.name.startswith(".")]
        except (PermissionError, OSError):
            entries = []
        try:
            below_root = self._fp_dir != self.root and self.root in self._fp_dir.parents
        except Exception:
            below_root = False
        if below_root:
            entries.insert(0, self._fp_dir.parent)
        self._fp_entries = entries
        self._fp_idx = 0
        self._fp_offset = 0

    def _handle_event(self, kind: str, payload):
        if kind == "warmup":
            phase, cur, total = payload
            self.warmup_phase = phase
            self.warmup_current = cur
            self.warmup_total = total
            if phase is None:
                self.warmup_active = False
            return
        if kind == "tool":
            desc, status = payload
            marker = {"start": "⋯", "done": "✓", "denied": "✗"}.get(status, "·")
            new_line = f"{marker} {desc}"
            if status in ("done", "denied"):
                for i in range(len(self.log) - 1, -1, -1):
                    role, text = self.log[i]
                    if role == "tool" and text == f"⋯ {desc}":
                        self.log[i] = ("tool", new_line)
                        return
            self.log.append(("tool", new_line))
            return
        self.thinking = False
        if kind in ("ai", "err"):
            delta = self.agent.total_tokens - self._last_total_tokens
            if delta > 0:
                self.stats["tokens"] = int(self.stats.get("tokens", 0)) + delta
            self._last_total_tokens = self.agent.total_tokens
            _save_stats(self.stats)
        self.log.append((kind, payload or ""))

    # ==== Commands ====
    def _run_command(self, raw: str):
        parts = raw[1:].strip().split(maxsplit=1)
        if not parts:
            return
        cmd = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""

        if cmd in {"exit", "quit", "q"}:
            self.should_quit = True
            return
        if not self.launched:
            self.launched = True
            self.scroll_offset = 0

        if cmd == "clear":
            self.log.clear()
            if len(self.agent.messages) >= 2:
                self.agent.messages = self.agent.messages[:2]
            elif self.agent.messages:
                self.agent.messages = self.agent.messages[:1]
            self.scroll_offset = 0
            return
        if cmd == "usage":
            self._modal = "usage"
            self._usage_scroll = 0
            return
        if cmd == "file":
            self._open_file_picker()
            return
        if cmd == "model":
            if not rest:
                self.add("err", f"Usage: /model <name>   (current: {self.model})")
                return
            if self.thinking:
                self.add("err", "Busy — wait for the current turn to finish.")
                return
            self._switch_model(rest)
            return
        if cmd == "shell":
            arg = rest.lower().strip()
            if arg in ("on", "enable", "true", "1"):
                self.shell_enabled = True
                self.agent.shell_enabled = True
                self.add(
                    "ai",
                    "Shell tool: ON. Model can now propose bash commands "
                    "(you still approve each one).",
                )
            elif arg in ("off", "disable", "false", "0"):
                self.shell_enabled = False
                self.agent.shell_enabled = False
                self.add("ai", "Shell tool: OFF.")
            elif arg == "":
                self.add(
                    "ai",
                    f"Shell tool is currently "
                    f"{'ON' if self.shell_enabled else 'OFF'}.\n"
                    "Usage: /shell on   |   /shell off",
                )
            else:
                self.add("err", "Usage: /shell on | /shell off")
            return
        if cmd == "map":
            try:
                m = self.agent.force_rebuild_map()
            except Exception as e:
                self.add("err", f"Map build failed: {type(e).__name__}: {e}")
                return
            self.add("ai", m)
            return
        if cmd == "help":
            self.add(
                "ai",
                (
                    "Commands\n"
                    "  /usage         lifetime stats\n"
                    "  /file          pick one file to focus on (also: Tab)\n"
                    "  /map           show / rebuild the workspace map\n"
                    '  /shell on|off  toggle the "shell" tool\n'
                    "  /model <name>  switch models\n"
                    "  /clear         clear conversation\n"
                    "  /exit          quit\n"
                    "\n"
                    "Tools\n"
                    "  read · ls · search · write · edit · fs_op · finish"
                    "  (+ shell if /shell on)\n"
                    "\n"
                    "Editing\n"
                    "  ←/→ Home/End   move the cursor within the input\n"
                    "  Backspace/Del  remove a character\n"
                    "  Tab            open file picker / autocomplete /commands\n"
                    "  Ctrl+W         delete previous word\n"
                    "  Ctrl+U         clear the input line\n"
                    "  Opt+Backspace  delete previous word (macOS)\n"
                    "  ↑/↓ PgUp/PgDn  scroll the conversation"
                ),
            )
            return
        self.add("err", f"Unknown command: /{cmd}")

    def _switch_model(self, name: str):
        try:
            asyncio.run_coroutine_threadsafe(self.client.unload(), self.loop).result(
                timeout=5
            )
        except Exception:
            pass

        self.model = name
        self.client = OllamaClient(model=name)
        self.agent = Agent(
            self.client,
            self.root,
            permission_cb=self._ask_permission,
            notify_cb=self._notify_tool,
            shell_enabled=self.shell_enabled,
        )
        self.log.clear()
        self.session_start = time.monotonic()
        self.scroll_offset = 0
        self._last_total_tokens = 0
        self.warmup_phase = "Starting"
        self.warmup_current = 0
        self.warmup_total = 0
        self.warmup_active = True
        self._warmup_thread = threading.Thread(
            target=self._run_warmup, name="agent-warmup", daemon=True
        )
        self._warmup_thread.start()
        self.add("ai", f"Switched to model: {name}")

    # ==== Main loop ====
    def run(self):
        self._setup_colors()
        curses.curs_set(1)
        self.stdscr.nodelay(True)
        FAST_MS, IDLE_MS = 50, 250
        self.stdscr.timeout(IDLE_MS)
        try:
            while not self.should_quit:
                while True:
                    try:
                        kind, payload = self.results.get_nowait()
                    except queue.Empty:
                        break
                    self._handle_event(kind, payload)

                needs_animation = (
                    self.thinking
                    or self._perm_title is not None
                    or self.warmup_phase is not None
                )
                self.stdscr.timeout(FAST_MS if needs_animation else IDLE_MS)

                self.draw()
                try:
                    ch = self.stdscr.getch()
                except KeyboardInterrupt:
                    break
                if ch != -1:
                    keys = [ch]
                    self.stdscr.timeout(0)
                    while True:
                        try:
                            nch = self.stdscr.getch()
                        except KeyboardInterrupt:
                            self.should_quit = True
                            break
                        if nch == -1:
                            break
                        keys.append(nch)
                    self._dispatch_keys(keys)
        finally:
            self._shutdown()

    def _shutdown(self):
        try:
            elapsed = time.monotonic() - self.session_start
            self.stats["uptime_sec"] = (
                float(self.stats.get("uptime_sec", 0.0)) + elapsed
            )
            _save_stats(self.stats)
        except Exception:
            pass
        try:
            self.agent.shutdown()
        except Exception:
            pass
        try:
            asyncio.run_coroutine_threadsafe(self.client.unload(), self.loop).result(
                timeout=5
            )
        except Exception:
            pass
        try:
            asyncio.run_coroutine_threadsafe(self.client.aclose(), self.loop).result(
                timeout=2
            )
        except Exception:
            pass
        self.loop.call_soon_threadsafe(self.loop.stop)


# ==== Entry point ====
def launch(model: str, root: Path):
    def _main(stdscr):
        TUI(stdscr, model, root).run()

    curses.wrapper(_main)
