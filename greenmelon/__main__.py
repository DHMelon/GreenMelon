"""CLI entry point.
"""

import argparse
import sys
from pathlib import Path

from .setup import preflight
from .tui import launch


# Basic ahh main
def main():
    ap = argparse.ArgumentParser(prog="greenmelon")
    ap.add_argument(
        "--model",
        default=None,
        help="Skip the model picker and use Ollama model directly.",
    )
    ap.add_argument("--root", default=".", type=Path)
    args = ap.parse_args()

    model = args.model or preflight()
    if not model:
        sys.exit(1)

    launch(model, args.root.resolve())


if __name__ == "__main__":
    main()
