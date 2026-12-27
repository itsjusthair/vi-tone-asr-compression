"""PhoWhisper: load, compress and decode. Needs the `asr` extra."""

from collections.abc import Sequence

import numpy as np
import torch
from hqq.core.quantize import BaseQuantizeConfig, HQQLinear
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from vi_tone_asr.grid import SAMPLE_RATE, Grid, Run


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


class Whisper:
    packages = ("torch", "transformers", "hqq")

    def __init__(self, grid: Grid, run: Run, device: str) -> None:
        source = {
            "pretrained_model_name_or_path": run.model,
            "revision": run.model_revision,
        }
        self.processor = WhisperProcessor.from_pretrained(**source)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            **source, dtype=torch.float16
        )
        self.model.to(device).eval()
        if run.bits is not None:
            compress(self.model, run.bits, grid.hqq)
        self.model_bytes = model_bytes(self.model)
        self.device = device
        self.decoding = {k: v for k, v in grid.decoding.items() if k != "batch_size"}

    def __call__(self, audio: Sequence[np.ndarray]) -> tuple[list[str], list[bool]]:
        """Return the text of each recording, and whether it was cut off."""
        inputs = self.processor(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            return_attention_mask=True,
        ).to(self.device, torch.float16)
        with torch.inference_mode():
            tokens = self.model.generate(**inputs, **self.decoding).cpu()
        # In Whisper's vocabulary, every text token comes before the end token.
        lengths = (tokens < self.model.config.eos_token_id).sum(dim=1).tolist()
        texts = self.processor.batch_decode(tokens, skip_special_tokens=True)
        return texts, [n >= self.decoding["max_new_tokens"] for n in lengths]
