"""Run one model at one precision and save its transcripts. Needs the `asr` extra."""

import io
import json
import platform
import subprocess
import time
from collections.abc import Iterator
from fnmatch import fnmatch
from importlib.metadata import version
from itertools import batched, islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile
import soxr
import torch
from huggingface_hub import HfApi, hf_hub_download

from vi_tone_asr.grid import SAMPLE_RATE, Grid, Run
from vi_tone_asr.records import Transcript, append, read


def recordings(dataset: dict, split: str) -> Iterator[tuple[str, bytes]]:
    """Yield (utt_id, audio file) in a fixed order, downloading files as needed."""
    source = {
        "repo_id": dataset["id"],
        "repo_type": "dataset",
        "revision": dataset["revision"],
    }
    for name in sorted(HfApi().list_repo_files(**source)):
        if not fnmatch(name, dataset["data_files"][split]):
            continue
        file = pq.ParquetFile(hf_hub_download(filename=name, **source))
        for rows in file.iter_batches(batch_size=16, columns=["filename", "audio"]):
            for row in rows.to_pylist():
                yield row["filename"].removesuffix(".wav"), row["audio"]["bytes"]


def decode_audio(data: bytes) -> np.ndarray:
    """Turn an audio file into 16 kHz mono samples."""
    samples, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return soxr.resample(samples.mean(axis=1), rate, SAMPLE_RATE)


def save_metadata(path: Path, settings: dict, environment: dict) -> None:
    """Record how the run was made, and refuse to mix settings in one file."""
    if path.exists() and json.loads(path.read_text())["settings"] != settings:
        raise RuntimeError(
            f"{path} was made with other settings. Move that run away first."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"settings": settings, "environment": environment}
    path.write_text(json.dumps(metadata, indent=2) + "\n")


def transcribe(
    grid: Grid, run: Run, split: str, out: Path, limit: int | None = None
) -> None:
    """Transcribe a split, continuing from any transcripts already saved."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Each model's own packages are only needed when it is used.
    if run.head is None:
        from vi_tone_asr.whisper import Whisper as Recognizer
    else:
        from vi_tone_asr.zipformer import ZipFormer as Recognizer
    recognize = Recognizer(grid, run, device)

    save_metadata(
        out / split / f"{run.run_id}.meta.json",
        settings={
            "run": run.settings(),
            "dataset": grid.dataset,
            "decoding": grid.decoding,
            "hqq": grid.hqq,
        },
        environment={
            "commit": subprocess.check_output(
                [
                    "git",
                    "describe",
                    "--always",
                    "--dirty",
                    "--abbrev=40",
                    "--exclude=*",
                ],
                text=True,
            ).strip(),
            "python": platform.python_version(),
            **{name: version(name) for name in recognize.packages},
            "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            "model_bytes": recognize.model_bytes,
        },
    )

    path = out / split / f"{run.run_id}.jsonl"
    done = {t.utt_id for t in read(path, Transcript)} if path.exists() else set()
    too_long = []

    def clips() -> Iterator[tuple[str, np.ndarray]]:
        for utt_id, data in islice(recordings(grid.dataset, split), limit):
            if utt_id in done:
                continue
            audio = decode_audio(data)
            if len(audio) > grid.dataset["max_audio_seconds"] * SAMPLE_RATE:
                too_long.append(utt_id)
                continue
            yield utt_id, audio

    for batch in batched(clips(), grid.decoding["batch_size"]):
        ids, audio = zip(*batch, strict=True)
        start = time.perf_counter()
        texts, cut_off = recognize(audio)
        seconds = (time.perf_counter() - start) / len(batch)

        append(
            path,
            [
                Transcript(
                    utt_id=utt_id,
                    hypothesis=text.strip(),
                    audio_seconds=len(clip) / SAMPLE_RATE,
                    decode_seconds=seconds,
                    cut_off=cut,
                )
                for utt_id, clip, text, cut in zip(
                    ids, audio, texts, cut_off, strict=True
                )
            ],
        )
        done.update(ids)
        print(f"{run.run_id}: {len(done)} saved, {seconds:.2f}s each", flush=True)

    print(f"{run.run_id}: finished, {len(too_long)} too long: {' '.join(too_long)}")
