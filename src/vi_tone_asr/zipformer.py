"""ZipFormer: load, compress and decode either output. Needs the `asr` extra.

The model is a TorchScript file, so its layers can't be swapped for HQQ ones.
Instead, HQQ rounds the weights and the rounded values are written back. The
transcripts show the effect of compression, but memory and speed don't, so the
size is calculated.
"""

import math
from collections.abc import Sequence

import kaldi_native_fbank as knf
import numpy as np
import torch
from hqq.core.quantize import BaseQuantizeConfig, HQQLinear
from huggingface_hub import hf_hub_download

from vi_tone_asr.grid import SAMPLE_RATE, Grid, Run

LINEAR = ("Linear", "ActivationDropoutAndLinear")
# The parts of the model that each output uses.
PARTS = {
    "ctc": ("encoder", "ctc_output"),
    "rnnt": ("encoder", "decoder", "joiner"),
}
BLANK = 0
# What the RNN-T decoder sees before the first token. -1 means "no token", which
# is not the same as a blank.
START = [-1, BLANK]


def features(audio: np.ndarray) -> torch.Tensor:
    """80 log-mel values per 10 ms, with the settings used in icefall."""
    options = knf.FbankOptions()
    options.frame_opts.samp_freq = SAMPLE_RATE
    options.frame_opts.dither = 0
    options.frame_opts.snip_edges = False
    options.mel_opts.num_bins = 80
    options.mel_opts.high_freq = -400
    fbank = knf.OnlineFbank(options)
    fbank.accept_waveform(SAMPLE_RATE, audio.tolist())
    fbank.input_finished()
    frames = [fbank.get_frame(i) for i in range(fbank.num_frames_ready)]
    return torch.from_numpy(np.stack(frames))


def compress(
    model: torch.jit.ScriptModule, bits: int, hqq: dict, device: str
) -> dict[int, int]:
    """Round the linear layers with HQQ, and return the size of each in bytes.

    The sizes are keyed by the address of the weights. One layer appears under
    two names, and the address shows that it is the same one.
    """
    config = BaseQuantizeConfig(nbits=bits, group_size=hqq["group_size"])
    sizes: dict[int, int] = {}
    for name, module in model.named_modules():
        if module.original_name not in LINEAR or name in hqq["skip_layers"]:
            continue
        weight = module.weight.data
        if weight.data_ptr() in sizes:
            continue
        linear = torch.nn.Linear(*reversed(weight.shape), bias=False, device="meta")
        linear.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
        layer = HQQLinear(linear, config, compute_dtype=torch.float16, device=device)
        weight.copy_(layer.dequantize())
        tensors = (layer.W_q, layer.meta["scale"], layer.meta["zero"])
        sizes[weight.data_ptr()] = sum(t.nbytes for t in tensors)
    if len(sizes) != hqq["compressed_layers"]:
        raise RuntimeError(
            f"compressed {len(sizes)} layers, expected {hqq['compressed_layers']}"
        )
    return sizes


class ZipFormer:
    packages = ("torch", "kaldi-native-fbank", "hqq")

    def __init__(self, grid: Grid, run: Run, device: str) -> None:
        source = {"repo_id": run.model, "revision": run.model_revision}
        path = hf_hub_download(filename="jit_script.pt", **source)
        self.model = torch.jit.load(path, map_location=device).eval()
        self.device = device
        self.head = run.head

        # Every precision starts from the 16-bit weights, as with PhoWhisper.
        # Calculations stay in 32-bit.
        for weights in self.model.parameters():
            weights.data.copy_(weights.data.half())
        sizes = {}
        if run.bits is not None:
            sizes = compress(self.model, run.bits, grid.hqq, device)
        used = {
            weights.data_ptr(): 2 * weights.numel()
            for part in PARTS[run.head]
            for weights in getattr(self.model, part).parameters()
        }
        self.model_bytes = sum(sizes.get(key, size) for key, size in used.items())

        # Despite its name, this file is the token table: one "token id" a line.
        path = hf_hub_download(filename="config.json", **source)
        with open(path, encoding="utf-8") as f:
            pairs = [line.rstrip("\n").rsplit(" ", 1) for line in f if line.strip()]
        self.tokens = {int(number): token for token, number in pairs}

    def __call__(self, audio: Sequence[np.ndarray]) -> tuple[list[str], list[bool]]:
        """Return the text of each recording. The output is never cut off."""
        clips = [features(clip) for clip in audio]
        inputs = torch.nn.utils.rnn.pad_sequence(
            clips, batch_first=True, padding_value=math.log(1e-10)
        ).to(self.device)
        lengths = torch.tensor([len(clip) for clip in clips], device=self.device)
        with torch.inference_mode():
            encoded, lengths = self.model.encoder(inputs, lengths)
            decode = self.ctc if self.head == "ctc" else self.rnnt
            # One row per recording and one column per frame, blank where the
            # frame adds nothing.
            frames = decode(encoded)
            after_end = torch.arange(frames.shape[1], device=self.device) >= (
                lengths.unsqueeze(1)
            )
            rows = frames.masked_fill(after_end, BLANK).tolist()
        texts = [self.text([token for token in row if token != BLANK]) for row in rows]
        return texts, [False] * len(texts)

    def ctc(self, encoded: torch.Tensor) -> torch.Tensor:
        """The best token of each frame, with repeats of the previous one blanked."""
        best = self.model.ctc_output(encoded).argmax(dim=-1)
        best[:, 1:] = best[:, 1:].masked_fill(best[:, 1:] == best[:, :-1], BLANK)
        return best

    def rnnt(self, encoded: torch.Tensor) -> torch.Tensor:
        """Greedy search with at most one token per frame."""
        context = torch.tensor([START] * len(encoded), device=self.device)
        decoded = self.model.decoder(context, need_pad=False).squeeze(1)
        columns = []
        for frame in encoded.unbind(dim=1):
            best = self.model.joiner(frame, decoded).argmax(dim=-1)
            columns.append(best)
            new = (best != BLANK).unsqueeze(1)
            if new.any():
                shifted = torch.cat([context[:, 1:], best.unsqueeze(1)], dim=1)
                context = torch.where(new, shifted, context)
                decoded = self.model.decoder(context, need_pad=False).squeeze(1)
        return torch.stack(columns, dim=1)

    def text(self, tokens: list[int]) -> str:
        pieces = [self.tokens[token] for token in tokens]
        return "".join(p for p in pieces if p != "<unk>").replace("▁", " ").strip()
