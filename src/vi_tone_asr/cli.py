"""The `vi-tone` command."""

import argparse
import sys
from pathlib import Path

from vi_tone_asr.grid import load_grid


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vi-tone")
    commands = parser.add_subparsers(dest="command")

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--grid",
        type=Path,
        default=Path("configs/grid.toml"),
        help="run list to read (default: %(default)s)",
    )
    commands.add_parser("runs", parents=[shared], help="list the experiment runs")

    transcribe = commands.add_parser(
        "transcribe", parents=[shared], help="run one model and save its transcripts"
    )
    transcribe.add_argument("run_id", help="a run listed by `vi-tone runs`")
    transcribe.add_argument("--split", choices=["valid", "test"], default="valid")
    transcribe.add_argument(
        "--limit", type=int, help="use only the first LIMIT recordings"
    )
    transcribe.add_argument(
        "--out",
        type=Path,
        default=Path("results/runs"),
        help="output folder (default: %(default)s)",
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

    if args.command == "runs":
        for run in grid.runs:
            print(run.run_id)
        return 0

    try:
        run = grid.get(args.run_id)
    except KeyError as error:
        print(error.args[0], file=sys.stderr)
        return 2

    # Imported here so that the other commands work without PyTorch.
    from vi_tone_asr import transcribe as asr

    asr.transcribe(grid, run, args.split, args.out, args.limit)
    return 0
