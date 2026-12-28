"""Run one model at one precision and save its transcripts. Needs the `asr` extra."""

import io
import json
import platform
import subprocess
import time
from collections.abc import Iterator
from dataclasses import asdict
from fnmatch import fnmatch
from importlib.metadata import version
from itertools import batched, islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile
import soxr
import torch
from hqq.core.quantize import BaseQuantizeConfig, HQQLinear
from huggingface_hub import HfApi, hf_hub_download
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from vi_tone_asr.grid import Grid, Run
from vi_tone_asr.records import Transcript, append, read

SAMPLE_RATE = 16_000  # what Whisper expects
HQQ_BITS = {"hqq8": 8, "hqq4": 4}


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


def compress(model: WhisperForConditionalGeneration, bits: int, hqq: dict) -> None:
    """Replace every linear layer, except the skipped ones, with an HQQ layer."""
    config = BaseQuantizeConfig(nbits=bits, group_size=hqq["group_size"])
    names = [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and name not in hqq["skip_layers"]
    ]
    for name in names:
        layer = HQQLinear(
            model.get_submodule(name),
            config,
            compute_dtype=torch.float16,
            device=str(model.device),
        )
        model.set_submodule(name, layer)

    # An encoder layer has 6 linear layers and a decoder layer has 10. Without
    # this check, a model that wasn't compressed could be saved as "4-bit".
    expected = 6 * model.config.encoder_layers + 10 * model.config.decoder_layers
    found = [m for m in model.modules() if isinstance(m, HQQLinear)]
    if len(found) != expected or any(m.meta["nbits"] != bits for m in found):
        raise RuntimeError(
            f"compressed {len(found)} layers to {bits} bits, expected {expected}"
        )


def model_bytes(model: torch.nn.Module) -> int:
    """Size of the weights in memory, including HQQ's scales and zero points."""
    tensors = [*model.parameters(), *model.buffers()]
    for module in model.modules():
        if isinstance(module, HQQLinear):
            tensors += [module.bias, module.meta["scale"], module.meta["zero"]]
    return sum(t.nbytes for t in tensors if t is not None)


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
    source = {
        "pretrained_model_name_or_path": run.model,
        "revision": run.model_revision,
    }
    processor = WhisperProcessor.from_pretrained(**source)
    model = WhisperForConditionalGeneration.from_pretrained(
        **source, dtype=torch.float16
    )
    model.to(device).eval()
    if run.precision != "fp16":
        compress(model, HQQ_BITS[run.precision], grid.hqq)

    save_metadata(
        out / split / f"{run.run_id}.meta.json",
        settings={
            "run": asdict(run),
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
            **{name: version(name) for name in ("torch", "transformers", "hqq")},
            "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            "model_bytes": model_bytes(model),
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

    decoding = dict(grid.decoding)
    batch_size = decoding.pop("batch_size")
    for batch in batched(clips(), batch_size):
        ids, audio = zip(*batch, strict=True)
        start = time.perf_counter()
        inputs = processor(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            return_attention_mask=True,
        ).to(device, torch.float16)
        with torch.inference_mode():
            tokens = model.generate(**inputs, **decoding).cpu()
        # In Whisper's vocabulary, every text token comes before the end token.
        lengths = (tokens < model.config.eos_token_id).sum(dim=1).tolist()
        texts = processor.batch_decode(tokens, skip_special_tokens=True)
        seconds = (time.perf_counter() - start) / len(batch)

        append(
            path,
            [
                Transcript(
                    utt_id=utt_id,
                    hypothesis=text.strip(),
                    audio_seconds=len(clip) / SAMPLE_RATE,
                    decode_seconds=seconds,
                    cut_off=length >= decoding["max_new_tokens"],
                )
                for utt_id, clip, text, length in zip(
                    ids, audio, texts, lengths, strict=True
                )
            ],
        )
        done.update(ids)
        print(f"{run.run_id}: {len(done)} saved, {seconds:.2f}s each", flush=True)

    print(f"{run.run_id}: finished, {len(too_long)} too long: {' '.join(too_long)}")
