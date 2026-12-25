# vi-tone-asr-compression

When [PhoWhisper](https://huggingface.co/vinai/PhoWhisper-small) is compressed to 8 and 4 bits, do tone errors grow faster than consonant and vowel errors, and does that depend on the speaker's region?

**Status:** work in progress, no results yet.

## Setup

Install [uv](https://docs.astral.sh/uv/), then:

```bash
uv sync
uv run vi-tone runs
```

No GPU or PyTorch is needed for this.

## Licence

The MIT licence covers the code in this repository only. It doesn't cover the [ViMD dataset](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset) or the PhoWhisper models, which have their own terms. No dataset audio, reference text or model transcripts are published here.
