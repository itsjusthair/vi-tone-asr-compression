"""The `vi-tone` command."""

import argparse
import sys
from pathlib import Path

from vi_tone_asr.grid import load_grid


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vi-tone")
    commands = parser.add_subparsers(dest="command")
    runs = commands.add_parser("runs", help="list the experiment runs")
    runs.add_argument(
        "--grid",
        type=Path,
        default=Path("configs/grid.toml"),
        help="run list to read (default: %(default)s)",
    )

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    try:
        grid = load_grid(args.grid)
    except FileNotFoundError:
        print(
            f"Run list not found: {args.grid}. "
            "Run this from the repository root, or pass --grid PATH.",
            file=sys.stderr,
        )
        return 2
    for run in grid.runs:
        print(run.run_id)
    return 0
