"""Setup: first-run preflight and model picker shown before the TUI launches."""

import curses
import os
import shutil
import subprocess
import sys

SUGGESTED_MODELS = [
    "qwen3.5:9b",
]


def _curses_pick(options: list[str], title: str) -> int | None:
    def _ui(stdscr):
        curses.curs_set(0)
        try:
            curses.use_default_colors()
            bg = -1
        except curses.error:
            bg = curses.COLOR_BLACK
        curses.start_color()
        curses.init_pair(1, curses.COLOR_BLACK, curses.COLOR_GREEN)
        curses.init_pair(2, curses.COLOR_GREEN, bg)
        curses.init_pair(3, curses.COLOR_MAGENTA, bg)

        idx = 0
        while True:
            stdscr.erase()
            h, w = stdscr.getmaxyx()
            try:
                stdscr.addstr(
                    1, 2, title[: w - 4], curses.color_pair(1) | curses.A_BOLD
                )
                stdscr.addstr(
                    2,
                    2,
                    "↑/↓ to move · Enter to select · Esc to cancel"[: w - 4],
                    curses.color_pair(3),
                )
            except curses.error:
                pass
            for i, opt in enumerate(options):
                y = 4 + i
                if y >= h - 1:
                    break
                marker = "▶ " if i == idx else "  "
                line = (marker + opt)[: w - 4]
                attr = (
                    curses.color_pair(1) | curses.A_BOLD
                    if i == idx
                    else curses.color_pair(2)
                )
                try:
                    stdscr.addstr(y, 2, line, attr)
                except curses.error:
                    pass
            stdscr.refresh()
            ch = stdscr.getch()
            if ch in (curses.KEY_UP, ord("k")):
                idx = (idx - 1) % len(options)
            elif ch in (curses.KEY_DOWN, ord("j")):
                idx = (idx + 1) % len(options)
            elif ch in (10, 13):
                return idx
            elif ch in (27, 3):
                return None

    return curses.wrapper(_ui)


def _ask(prompt: str, default_yes: bool = False) -> bool:
    suffix = "[Y/n]" if default_yes else "[y/N]"
    ans = input(f"{prompt} {suffix} ").strip().lower()
    if not ans:
        return default_yes
    return ans in {"y", "yes"}


def _is_remote_host(host: str) -> bool:
    for local in (
        "http://localhost",
        "http://127.0.0.1",
        "http://::1",
    ):
        if host.startswith(local):
            return False
    return True


def _remote_models(host: str) -> list[str] | None:
    try:
        import httpx

        r = httpx.get(f"{host}/api/tags", timeout=15.0)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return None


def _list_models() -> list[str] | None:
    try:
        r = subprocess.run(
            ["ollama", "list"], capture_output=True, text=True, timeout=5
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    lines = r.stdout.strip().splitlines()
    if len(lines) <= 1:
        return []
    return [line.split()[0] for line in lines[1:] if line.strip()]


def _check_ripgrep() -> bool:
    """Verify ripgrep is on PATH and offer to install it when missing."""
    if shutil.which("rg"):
        return True
    print("Ripgrep (rg) is not installed — the `search` tool needs it.")
    if sys.platform == "darwin" and shutil.which("brew"):
        if _ask("Install it now (via Homebrew)?", default_yes=True):
            print("Running: brew install ripgrep")
            r = subprocess.run(["brew", "install", "ripgrep"])
            if r.returncode == 0 and shutil.which("rg"):
                print("Installed.")
                return True
            print(
                "Install failed. "
                "See https://github.com/BurntSushi/ripgrep#installation"
            )
    elif sys.platform.startswith("linux"):
        for cmd, install_cmd in (
            ("apt-get", ["sudo", "apt-get", "install", "-y", "ripgrep"]),
            ("dnf", ["sudo", "dnf", "install", "-y", "ripgrep"]),
            ("pacman", ["sudo", "pacman", "-S", "--noconfirm", "ripgrep"]),
        ):
            if shutil.which(cmd):
                if _ask(f"Install it now (via {cmd})?", default_yes=True):
                    print(f"Running: {' '.join(install_cmd)}")
                    r = subprocess.run(install_cmd)
                    if r.returncode == 0 and shutil.which("rg"):
                        print("Installed.")
                        return True
                    print(
                        "Install failed. "
                        "See https://github.com/BurntSushi/ripgrep#installation"
                    )
                break
    print(
        'Continuing without ripgrep. The "search" tool will fail until '
        "it is installed."
    )
    return False


def _install_ollama() -> bool:
    print("Ollama is not installed.")
    if not _ask("Install it now (via Homebrew)?"):
        print("Cannot continue without ollama. https://ollama.com/download")
        return False
    if not shutil.which("brew"):
        print("Homebrew not found. Install at https://brew.sh and run again.")
        return False
    print("Running: brew install ollama")
    r = subprocess.run(["brew", "install", "ollama"])
    if r.returncode != 0:
        print("Install failed.")
        return False
    print(
        "Installed. You may need to start the daemon with: ollama serve (you probably don't actually have to)"
    )
    return True


def _pull_model(name: str) -> bool:
    print(f"Running: ollama pull {name}")
    r = subprocess.run(["ollama", "pull", name])
    return r.returncode == 0


def _choose_model(models: list[str]) -> str | None:
    options = list(models) + ["(pull a different model)"]
    idx = _curses_pick(options, " Select a model ")
    if idx is None:
        return None
    if idx < len(models):
        return models[idx]
    name = input("Model to pull (e.g. qwen3.5:9b): ").strip()
    if not name:
        return None
    return name if _pull_model(name) else None


def preflight() -> str | None:
    _check_ripgrep()
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

    if _is_remote_host(host):
        models = _remote_models(host)
        if models is None:
            print(
                f"Cannot reach Ollama at {host}.\n"
                "Check that the remote host is running Ollama and listening on 0.0.0.0.",
                file=sys.stderr,
            )
            return None
        if not models:
            name = input(
                f"No models found on {host}. Enter model name to use: "
            ).strip()
            return name or None
        return _choose_model(models)

    if not shutil.which("ollama"):
        if not _install_ollama():
            return None

    models = _list_models()
    if models is None:
        print(
            "Ollama is installed, daemon isn't responding.\n"
            "Make sure Ollama is running on your device."
            "Then launch Green Melon again.",
            file=sys.stderr,
        )
        return None

    if not models:
        print("No models installed. Pick one to pull:")
        options = list(SUGGESTED_MODELS) + ["(cancel)"]
        idx = _curses_pick(options, " Pull a model ")
        if idx is None or idx == len(SUGGESTED_MODELS):
            return None
        choice = SUGGESTED_MODELS[idx]
        return choice if _pull_model(choice) else None

    return _choose_model(models)
