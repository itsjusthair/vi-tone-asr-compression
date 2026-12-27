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

    stats = commands.add_parser(
        "stats", parents=[shared], help="score the finished runs and write the tables"
    )
    stats.add_argument("--split", choices=["valid", "test"], default="valid")
    stats.add_argument(
        "--runs",
        type=Path,
        default=Path("results/runs"),
        help="folder with the transcripts (default: %(default)s)",
    )
    stats.add_argument(
        "--out",
        type=Path,
        default=Path("results/tables"),
        help="output folder (default: %(default)s)",
    )

    plot = commands.add_parser(
        "plot", parents=[shared], help="draw the charts from the tables"
    )
    plot.add_argument("--split", choices=["valid", "test"], default="valid")
    plot.add_argument(
        "--tables",
        type=Path,
        default=Path("results/tables"),
        help="folder with the tables (default: %(default)s)",
    )
    plot.add_argument(
        "--out",
        type=Path,
        default=Path("results/figures"),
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

    if args.command == "stats":
        from vi_tone_asr.records import Reference, append, read
        from vi_tone_asr.stats import report

        runs = args.runs / args.split
        path = runs / "references.jsonl"
        if not path.exists():
            # Imported here because it needs the `analysis` group.
            from vi_tone_asr.references import download

            append(path, download(grid.dataset, args.split))
        text = report(grid, args.split, runs, read(path, Reference))
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"{args.split}.md").write_text(text)
        print(text)
        return 0

    if args.command == "plot":
        # Imported here because it needs the `analysis` group.
        from vi_tone_asr.plot import plot as draw

        table = args.tables / f"{args.split}.md"
        if not table.exists():
            print(f"{table} not found. Run `vi-tone stats` first.", file=sys.stderr)
            return 2
        for path in draw(table, args.split, args.out):
            print(path)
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
