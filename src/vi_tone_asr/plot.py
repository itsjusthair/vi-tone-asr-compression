"""Draw the two result charts from the tables written by `vi-tone stats`."""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PRECISIONS = {"fp16": "16-bit", "hqq8": "8-bit", "hqq4": "4-bit"}

TONE, OTHER = "#257de0", "#f47230"  # a pair that colour-blind readers can tell apart
STYLE = {
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.linewidth": 0.8,
    "axes.axisbelow": True,
    "grid.color": "#e4e4e4",
    "grid.linewidth": 0.6,
    "legend.fontsize": 8,
    "lines.markersize": 4.5,
    "savefig.dpi": 300,
}


def read_table(text: str, heading: str) -> list[dict[str, str]]:
    """The rows of the table under a heading, by column name."""
    section = text.split(f"\n## {heading}\n")[1].split("\n## ")[0]
    lines = [line for line in section.splitlines() if line.startswith("|")]
    header, _, *rows = [[c.strip() for c in x.strip("|").split("|")] for x in lines]
    return [dict(zip(header, row, strict=True)) for row in rows]


def plot_growth(text: str, path: Path) -> None:
    """Change in each kind of error since 16-bit, for every model."""
    models: dict[str, dict[str, tuple[int, int]]] = {}
    for row in read_table(text, "Error counts, without loops"):
        other = int(row["Onset only"]) + int(row["Rime only"])
        counts = int(row["Tone only"]), other
        models.setdefault(row["Model"], {})[row["Precision"]] = counts

    figure, axes = plt.subplots(
        1, len(models), figsize=(7, 2.5), sharey=True, layout="constrained"
    )
    series = [("Tone only", TONE, "o-"), ("Onset or rime only", OTHER, "s-")]
    for axis, (model, counts) in zip(axes, models.items(), strict=True):
        for i, (label, color, style) in enumerate(series):
            growth = [100 * (counts[p][i] / counts["fp16"][i] - 1) for p in PRECISIONS]
            axis.plot(PRECISIONS.values(), growth, style, color=color, label=label)
        axis.set_title(model)
        axis.margins(x=0.12)
        axis.grid(axis="y")
    axes[0].set_ylabel("Change in errors (%)")
    axes[-1].legend(loc="upper left")
    figure.supxlabel("Weight precision", size=9)
    figure.savefig(path)
    plt.close(figure)


def plot_ratio(text: str, path: Path) -> None:
    """Relative tone growth of every model, with its 95% interval."""
    rows = read_table(text, "Relative tone growth")
    precisions = [p for p in PRECISIONS if any(r["Precision"] == p for r in rows)]
    figure, axes = plt.subplots(
        1,
        len(precisions),
        figsize=(7, 2.1),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for axis, precision in zip(axes, precisions, strict=True):
        chosen = [r for r in rows if r["Precision"] == precision]
        axis.axvline(1, color="#666666", lw=1, ls="--", zorder=1)
        for y, row in enumerate(chosen):
            value, low, high = map(float, re.findall(r"[\d.]+", row["All"]))
            axis.errorbar(
                value,
                y,
                xerr=[[value - low], [high - value]],
                fmt="D" if "Average" in row["Model"] else "o",
                color=TONE,
                capsize=3,
            )
        axis.set_title(PRECISIONS[precision])
        axis.set_yticks(
            range(len(chosen)),
            ["Average" if "Average" in r["Model"] else r["Model"] for r in chosen],
        )
        axis.grid(axis="x")
    axes[0].set_ylim(len(chosen) - 0.5, -0.5)
    figure.supxlabel("Relative tone growth", size=9)
    figure.savefig(path)
    plt.close(figure)


def plot(table: Path, split: str, folder: Path) -> list[Path]:
    text = table.read_text()
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{split}-{name}.png" for name in ("error-growth", "tone-ratio")]
    with plt.rc_context(STYLE):
        plot_growth(text, paths[0])
        plot_ratio(text, paths[1])
    return paths
