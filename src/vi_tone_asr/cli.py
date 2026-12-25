"""The `vi-tone` command."""

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vi-tone")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("runs", help="list the experiment runs")

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
    return 0
