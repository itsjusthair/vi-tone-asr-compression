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

## Running on Kaggle

Kaggle only turns audio into transcripts. Scoring and charts run on the laptop.

You need a phone-verified Kaggle account, PhoWhisper's terms accepted on Hugging Face, and a Hugging Face read token.

1. Push your code, then set `COMMIT` in `notebooks/kaggle_run.ipynb` to the full hash of the pushed commit.
2. Import the notebook into Kaggle. Choose **GPU T4 x2** and turn the internet on.
3. Add the token under Add-ons > Secrets as `HF_TOKEN`.
4. Choose **Save Version** with "Save & Run All". The log should show two T4 GPUs, the same `torch` version before and after the install, and 9 run IDs.

The notebook installs plain `.`, never `.[asr]`, because the extra can replace Kaggle's GPU build of PyTorch with the CPU one.

## Licence

The MIT licence covers the code in this repository only. It doesn't cover the [ViMD dataset](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset) or the PhoWhisper models, which have their own terms. No dataset audio, reference text or model transcripts are published here.
