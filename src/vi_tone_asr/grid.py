"""The list of experiment runs, read from a file in configs/."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

SAMPLE_RATE = 16_000  # what every model here expects


@dataclass(frozen=True)
class Run:
    run_id: str
    model: str
    model_revision: str
    precision: str
    name: str  # what the tables call the model
    head: str | None = None  # which output to use, for a model with several

    @property
    def bits(self) -> int | None:
        """Bits per weight, or None for the original 16-bit model."""
        if self.precision == "fp16":
            return None
        return int(self.precision.removeprefix("hqq"))

    def settings(self) -> dict:
        """What is saved with the transcripts to identify this run."""
        settings = {
            "run_id": self.run_id,
            "model": self.model,
            "model_revision": self.model_revision,
            "precision": self.precision,
        }
        return settings if self.head is None else {**settings, "head": self.head}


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
    runs = []
    for model in config["models"]:
        for head in model.get("heads", [None]):
            name = model.get("name", model["id"].rsplit("/", 1)[-1])
            if head is not None:
                name = f"{name}-{head}"
            runs += [
                Run(
                    run_id=f"{name.lower()}_{precision}",
                    model=model["id"],
                    model_revision=model["revision"],
                    precision=precision,
                    name=name,
                    head=head,
                )
                for precision in config["precisions"]
            ]
    return Grid(config["dataset"], config["decoding"], config["hqq"], tuple(runs))
