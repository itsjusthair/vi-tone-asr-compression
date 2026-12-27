"""Compare how fast each type of error grows when a model is compressed."""

import json
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path

import jiwer
import numpy as np

from vi_tone_asr.grid import Grid
from vi_tone_asr.normalize import normalize
from vi_tone_asr.records import Reference, Transcript, read
from vi_tone_asr.score import compare, has_loop

ORIGINAL = "fp16"
RESAMPLES = 5_000
REGIONS = ("North", "Central", "South")

COUNTS_HEADER = (
    "Model | Precision | Tone only | Onset only | Rime only | Several parts | "
    "Inserted | Deleted | Foreign"
)
MAIN_NOTE = (
    "Growth of tone-only errors divided by growth of onset-only and rime-only errors, "
    "with a 95% interval from resampling speakers. Above 1 means tone errors grew "
    "faster."
)
DECODER_NOTE = (
    "The last row of each precision divides the growth of CTC by the growth of RNN-T. "
    "Above 1 suggests that the decoder hides tone errors added by compression."
)
EXTRA_NOTE = (
    "The same ratio, but counting a part whenever it is wrong, alone or with others."
)


@dataclass(frozen=True)
class Score:
    """The errors in one recording."""

    kinds: Counter[str]
    regional: Counter[str]  # the part of `kinds` between merged sounds
    loop: bool


@dataclass(frozen=True)
class Result:
    """One run, scored."""

    scores: dict[str, Score]
    wer: float
    cut_off: int
    megabytes: float
    settings: dict


Count = Callable[[Score], int]
# One model: scores at 16-bit, scores when compressed, and the recordings to use.
Pair = tuple[dict[str, Score], dict[str, Score], list[Reference]]


def only(*kinds: str, regional: bool = True) -> Count:
    """Count errors of exactly these kinds, with or without regional pairs."""

    def count(score: Score) -> int:
        return sum(
            score.kinds[kind] - (0 if regional else score.regional[kind])
            for kind in kinds
        )

    return count


def involving(part: str) -> Count:
    """Count errors where this part is wrong, alone or with other parts."""
    return lambda score: sum(
        n for kind, n in score.kinds.items() if part in kind.split("+")
    )


def score_run(path: Path, references: dict[str, Reference]) -> Result:
    transcripts = read(path, Transcript)
    refs = [normalize(references[t.utt_id].text) for t in transcripts]
    hyps = [normalize(t.hypothesis) for t in transcripts]
    scores = {}
    for transcript, ref, hyp in zip(transcripts, refs, hyps, strict=True):
        edits = compare(ref, hyp)
        scores[transcript.utt_id] = Score(
            kinds=Counter(e.kind for e in edits),
            regional=Counter(e.kind for e in edits if e.regional),
            loop=has_loop(hyp),
        )
    metadata = json.loads(path.with_suffix(".meta.json").read_text())
    return Result(
        scores=scores,
        wer=jiwer.wer([" ".join(r) for r in refs], [" ".join(h) for h in hyps]),
        cut_off=sum(t.cut_off for t in transcripts),
        megabytes=metadata["environment"]["model_bytes"] / 1e6,
        settings=metadata["settings"],
    )


def relative_growth(
    models: list[Pair],
    top: Count,
    bottom: Count,
    region: str | None = None,
    weights: Sequence[float] | None = None,
) -> tuple[float, float, float]:
    """Growth of `top` errors over growth of `bottom` errors, with a 95% interval.

    With several models, this is their geometric mean, or with weights (1, -1),
    the first divided by the second. The interval comes from resampling
    speakers, because recordings from one speaker are related. The same
    speakers are drawn for every model and precision.
    """
    chosen = [
        (original, compressed, [r for r in kept if region in (None, r.region)])
        for original, compressed, kept in models
    ]
    names = sorted({r.speaker_id for *_, kept in chosen for r in kept})
    index = {name: i for i, name in enumerate(names)}
    draws = np.random.default_rng(0).multinomial(
        len(names), np.full(len(names), 1 / len(names)), size=RESAMPLES
    )

    def log_ratio(t: np.ndarray) -> np.ndarray:
        return np.log((t[0] / t[1]) / (t[2] / t[3]))

    values, resampled = [], []
    for original, compressed, kept in chosen:
        totals = np.zeros((4, len(names)))
        for r in kept:
            before, after = original[r.utt_id], compressed[r.utt_id]
            totals[:, index[r.speaker_id]] += (
                top(after),
                top(before),
                bottom(after),
                bottom(before),
            )
        values.append(log_ratio(totals.sum(axis=1)))
        resampled.append(log_ratio(totals @ draws.T))
    if weights is None:
        weights = np.full(len(models), 1 / len(models))
    low, high = np.quantile(np.dot(weights, resampled), [0.025, 0.975])
    return tuple(float(np.exp(x)) for x in (np.dot(weights, values), low, high))


def growth(*args, **options) -> str:
    return "{:.2f} ({:.2f}–{:.2f})".format(*relative_growth(*args, **options))


def table(header: str, rows: Iterable[Iterable[object]]) -> str:
    columns = header.split(" | ")
    lines = [columns, ["---"] * len(columns), *rows]
    return "\n".join(f"| {' | '.join(map(str, line))} |" for line in lines)


def report(grid: Grid, split: str, folder: Path, references: list[Reference]) -> str:
    """Score every finished run of a split and write the tables as Markdown."""
    by_id = {r.utt_id: r for r in references}
    runs = [run for run in grid.runs if (folder / f"{run.run_id}.jsonl").exists()]
    paths = [folder / f"{run.run_id}.jsonl" for run in runs]
    with ProcessPoolExecutor() as pool:
        results = dict(
            zip(runs, pool.map(score_run, paths, repeat(by_id)), strict=True)
        )

    notes = [
        f"- **{run.run_id} was made with other settings than the current grid.**"
        for run, result in results.items()
        if any(
            result.settings[name] != getattr(grid, name)
            for name in ("dataset", "decoding", "hqq")
        )
    ]
    # The outputs of one model are compared with each other, so they must cover
    # the same recordings, and a loop in one run removes the recording from all.
    has_heads = any(run.head for run in runs)
    looped = set()
    if has_heads:
        if len({frozenset(result.scores) for result in results.values()}) > 1:
            raise ValueError("the runs cover different recordings")
        looped = {
            i for result in results.values() for i, s in result.scores.items() if s.loop
        }
        notes.append("- Sizes are calculated, not measured.")

    overview, counts = [], []
    pairs: dict[str, dict[str, Pair]] = {}  # by precision, then by model
    for name in dict.fromkeys(run.name for run in runs):
        by_precision = {r.precision: results[r] for r in runs if r.name == name}
        ids = list(next(iter(by_precision.values())).scores)
        if any(result.scores.keys() != set(ids) for result in by_precision.values()):
            raise ValueError(f"{name}: the runs cover different recordings")

        # A loop at one precision removes the recording from all of them, so
        # that every precision is compared on the same recordings.
        kept = [
            by_id[i]
            for i in ids
            if i not in looped
            and not any(result.scores[i].loop for result in by_precision.values())
        ]
        notes.append(f"- {name}: {len(ids) - len(kept)} recordings left out for loops.")

        for precision, result in by_precision.items():
            loops = sum(score.loop for score in result.scores.values())
            size, wer = f"{result.megabytes:.1f}", f"{result.wer:.1%}"
            overview.append(
                [name, precision, size, len(ids), wer, loops, result.cut_off]
            )
            total = sum((result.scores[r.utt_id].kinds for r in kept), Counter())
            several = sum(n for kind, n in total.items() if "+" in kind)
            single = [total[kind] for kind in ("tone", "onset", "rime")]
            other = [total[kind] for kind in ("insert", "delete", "foreign")]
            counts.append([name, precision, *single, several, *other])

        original = by_precision.pop(ORIGINAL, None)
        if original is None:
            notes.append(f"- {name}: no {ORIGINAL} run yet, so no growth to report.")
            continue
        for precision, result in by_precision.items():
            pair = original.scores, result.scores, kept
            pairs.setdefault(precision, {})[name] = pair

    tone, others = only("tone"), only("onset", "rime")
    main, extra = [], []
    for precision, by_model in pairs.items():
        groups = [(name, [pair], None) for name, pair in by_model.items()]
        if len(by_model) > 1:
            if has_heads:
                combined, weights = "**CTC ÷ RNN-T**", (1, -1)
            else:
                combined, weights = f"**Average of {len(by_model)}**", None
            groups.append((combined, list(by_model.values()), weights))
        for name, models, weights in groups:
            distinct = growth(
                models,
                only("tone", regional=False),
                only("onset", "rime", regional=False),
                weights=weights,
            )
            overall, *by_region = [
                growth(models, tone, others, region, weights=weights)
                for region in (None, *REGIONS)
            ]
            main.append([name, precision, overall, distinct, *by_region])
            parts = [involving("onset"), involving("rime")]
            extra.append(
                [name, precision]
                + [
                    growth(models, involving("tone"), part, weights=weights)
                    for part in parts
                ]
            )

    compared = has_heads and any(len(by_model) > 1 for by_model in pairs.values())
    sections = [
        f"# Results on the {split} split",
        "\n".join(notes),
        "## Runs",
        table("Model | Precision | MB | Recordings | WER | Loops | Cut off", overview),
        "## Error counts, without loops",
        table(COUNTS_HEADER, counts),
        "## Relative tone growth",
        f"{MAIN_NOTE} {DECODER_NOTE}" if compared else MAIN_NOTE,
        table(
            f"Model | Precision | All | No regional pairs | {' | '.join(REGIONS)}", main
        ),
        "## Extra check: any error with a wrong tone",
        EXTRA_NOTE,
        table("Model | Precision | Tone / onset | Tone / rime", extra),
    ]
    return "\n\n".join(sections) + "\n"
