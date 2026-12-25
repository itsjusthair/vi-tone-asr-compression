"""The list of experiment runs, read from configs/grid.toml."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Run:
    run_id: str
    model: str
    model_revision: str
    precision: str


@dataclass(frozen=True)
class Grid:
    dataset: dict
    decoding: dict
    hqq: dict
    runs: tuple[Run, ...]

    def get(self, run_id: str) -> Run:
        for run in self.runs:
            if run.run_id == run_id:
                return run
        valid = ", ".join(run.run_id for run in self.runs)
        raise KeyError(f"unknown run {run_id!r}; valid runs: {valid}")


def load_grid(path: Path) -> Grid:
    with path.open("rb") as f:
        config = tomllib.load(f)
    runs = tuple(
        Run(
            run_id=f"{model['id'].rsplit('/', 1)[-1].lower()}_{precision}",
            model=model["id"],
            model_revision=model["revision"],
            precision=precision,
        )
        for model in config["models"]
        for precision in config["precisions"]
    )
    return Grid(config["dataset"], config["decoding"], config["hqq"], runs)
