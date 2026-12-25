"""The JSON Lines files that Kaggle writes and the laptop reads.

A line counts as complete only if it ends in a newline. A session that stops
in the middle of a write can leave one incomplete line at the end of a file:
`read` skips it with a warning, and `append` removes it before writing.
"""

import json
import warnings
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Reference:
    utt_id: str
    speaker_id: str
    region: str
    province: str
    text: str


@dataclass(frozen=True)
class Transcript:
    utt_id: str
    hypothesis: str
    audio_seconds: float
    decode_seconds: float
    cut_off: bool  # the output reached max_new_tokens before it ended


def append(path: Path, records: Iterable[Reference | Transcript]) -> None:
    lines = "".join(
        json.dumps(asdict(record), ensure_ascii=False) + "\n" for record in records
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        f.seek(0)
        f.truncate(f.read().rfind(b"\n") + 1)
        f.write(lines.encode())


def read[T: Reference | Transcript](path: Path, kind: type[T]) -> list[T]:
    *lines, incomplete = path.read_bytes().split(b"\n")
    if incomplete:
        warnings.warn(f"{path}: skipped an incomplete last line", stacklevel=2)

    records: dict[str, T] = {}
    for number, line in enumerate(lines, start=1):
        try:
            record = kind(**json.loads(line.decode()))
        except (ValueError, TypeError) as error:
            raise ValueError(
                f"{path}, line {number}: not a valid {kind.__name__}: {error}"
            ) from error
        if record.utt_id in records:
            raise ValueError(f"{path}, line {number}: duplicate ID {record.utt_id}")
        records[record.utt_id] = record
    return list(records.values())
