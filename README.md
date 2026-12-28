# vi-tone-asr-compression

When [PhoWhisper](https://huggingface.co/vinai/PhoWhisper-small) is compressed to 8 and 4 bits, do tone errors grow faster than consonant and vowel errors, and does that depend on the speaker's region?

Status: work in progress. The test split has not been used yet.

## Preliminary results

We transcribed 1,839 recordings from the [ViMD](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset) validation split with PhoWhisper tiny, base and small at 16, 8 and 4 bits. The same split was used to choose the settings, so these results still need to be confirmed on the test split.

| Model | WER 16-bit | WER 8-bit | WER 4-bit |
|---|---|---|---|
| PhoWhisper-tiny | 24.9% | 24.7% | 34.3% |
| PhoWhisper-base | 19.9% | 20.1% | 23.3% |
| PhoWhisper-small | 15.4% | 15.6% | 16.1% |

Quantization to 8 bits has almost no effect on word error rate (WER). At 4 bits, the smaller the model, the larger the loss.

![Change in tone errors and in onset or rime errors at each precision, for three models](results/figures/valid-error-growth.png)

*Figure 1. Change in the number of errors relative to 16-bit, for syllables where only the tone is wrong and syllables where only the onset (first consonant) or only the rime (vowel and ending) is wrong. ViMD validation split.*

![Relative tone growth of three models and their average at 8 and 4 bits](results/figures/valid-tone-ratio.png)

*Figure 2. Growth of tone errors divided by growth of onset and rime errors. The dashed line marks equal growth. Bars are 95% intervals from resampling speakers. ViMD validation split.*

At 4 bits, tone errors grew 1.04 times as fast as onset and rime errors on average (95% interval 1.00 to 1.08). The interval includes equal growth, so we can't conclude that tone is affected more. We found no consistent difference between Northern, Central and Southern speakers.

All the numbers are in [results/tables/valid.md](results/tables/valid.md). To redraw the charts from them:

```bash
uv run --group analysis vi-tone plot
```

## Setup

Install [uv](https://docs.astral.sh/uv/), then:

```bash
uv sync
uv run vi-tone runs
```

No GPU or PyTorch is needed for this.

## Licence

The MIT licence covers the code in this repository only. It doesn't cover the [ViMD dataset](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset) or the PhoWhisper models, which have their own terms. No dataset audio, reference text or model transcripts are published here.
