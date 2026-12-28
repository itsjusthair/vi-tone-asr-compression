# Results on the valid split

- PhoWhisper-tiny: 52 recordings left out for loops.
- PhoWhisper-base: 6 recordings left out for loops.
- PhoWhisper-small: 1 recordings left out for loops.

## Runs

| Model | Precision | MB | Recordings | WER | Loops | Cut off |
| --- | --- | --- | --- | --- | --- | --- |
| PhoWhisper-tiny | fp16 | 75.5 | 1839 | 24.9% | 8 | 6 |
| PhoWhisper-tiny | hqq8 | 60.0 | 1839 | 24.7% | 7 | 5 |
| PhoWhisper-tiny | hqq4 | 51.8 | 1839 | 34.3% | 46 | 27 |
| PhoWhisper-base | fp16 | 145.2 | 1839 | 19.9% | 0 | 0 |
| PhoWhisper-base | hqq8 | 103.9 | 1839 | 20.1% | 1 | 1 |
| PhoWhisper-base | hqq4 | 81.9 | 1839 | 23.3% | 5 | 4 |
| PhoWhisper-small | fp16 | 483.5 | 1839 | 15.4% | 0 | 0 |
| PhoWhisper-small | hqq8 | 297.7 | 1839 | 15.6% | 1 | 1 |
| PhoWhisper-small | hqq4 | 198.6 | 1839 | 16.1% | 0 | 0 |

## Error counts, without loops

| Model | Precision | Tone only | Onset only | Rime only | Several parts | Inserted | Deleted | Foreign |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PhoWhisper-tiny | fp16 | 1330 | 1457 | 2958 | 9327 | 8601 | 2313 | 372 |
| PhoWhisper-tiny | hqq8 | 1335 | 1446 | 2985 | 9301 | 8552 | 2415 | 373 |
| PhoWhisper-tiny | hqq4 | 1630 | 1683 | 3677 | 12388 | 9319 | 2838 | 410 |
| PhoWhisper-base | fp16 | 1197 | 1310 | 2645 | 8167 | 5974 | 3793 | 361 |
| PhoWhisper-base | hqq8 | 1192 | 1319 | 2652 | 8192 | 5998 | 3798 | 356 |
| PhoWhisper-base | hqq4 | 1435 | 1476 | 3082 | 9672 | 5791 | 4747 | 383 |
| PhoWhisper-small | fp16 | 745 | 884 | 1859 | 4924 | 7198 | 2284 | 348 |
| PhoWhisper-small | hqq8 | 736 | 892 | 1841 | 4920 | 7179 | 2281 | 352 |
| PhoWhisper-small | hqq4 | 858 | 1002 | 1969 | 5408 | 6726 | 2770 | 358 |

## Relative tone growth

Growth of tone-only errors divided by growth of onset-only and rime-only errors, with a 95% interval from resampling speakers. Above 1 means tone errors grew faster.

| Model | Precision | All | No regional pairs | North | Central | South |
| --- | --- | --- | --- | --- | --- | --- |
| PhoWhisper-tiny | hqq8 | 1.00 (0.97–1.03) | 1.00 (0.98–1.03) | 0.99 (0.93–1.05) | 1.00 (0.97–1.04) | 1.01 (0.94–1.07) |
| PhoWhisper-base | hqq8 | 0.99 (0.97–1.02) | 1.00 (0.97–1.02) | 1.04 (1.00–1.08) | 0.99 (0.95–1.03) | 0.94 (0.89–1.00) |
| PhoWhisper-small | hqq8 | 0.99 (0.96–1.02) | 1.00 (0.97–1.03) | 0.98 (0.94–1.01) | 1.00 (0.96–1.04) | 1.00 (0.95–1.06) |
| **Average of 3** | hqq8 | 0.99 (0.98–1.01) | 1.00 (0.98–1.01) | 1.00 (0.97–1.03) | 1.00 (0.98–1.02) | 0.98 (0.95–1.02) |
| PhoWhisper-tiny | hqq4 | 1.01 (0.95–1.08) | 1.02 (0.96–1.09) | 1.01 (0.89–1.16) | 0.98 (0.90–1.08) | 1.09 (0.96–1.25) |
| PhoWhisper-base | hqq4 | 1.04 (0.97–1.11) | 1.05 (0.98–1.12) | 0.92 (0.81–1.05) | 1.11 (1.00–1.22) | 1.04 (0.90–1.20) |
| PhoWhisper-small | hqq4 | 1.06 (0.99–1.14) | 1.08 (1.00–1.16) | 1.09 (0.94–1.26) | 1.09 (0.98–1.20) | 1.00 (0.86–1.17) |
| **Average of 3** | hqq4 | 1.04 (1.00–1.08) | 1.05 (1.01–1.09) | 1.01 (0.93–1.09) | 1.06 (1.00–1.12) | 1.04 (0.96–1.13) |

## Extra check: any error with a wrong tone

The same ratio, but counting a part whenever it is wrong, alone or with others.

| Model | Precision | Tone / onset | Tone / rime |
| --- | --- | --- | --- |
| PhoWhisper-tiny | hqq8 | 1.00 (0.99–1.01) | 1.00 (0.99–1.01) |
| PhoWhisper-base | hqq8 | 1.00 (0.98–1.01) | 1.00 (0.99–1.01) |
| PhoWhisper-small | hqq8 | 1.00 (1.00–1.01) | 1.00 (0.99–1.01) |
| **Average of 3** | hqq8 | 1.00 (0.99–1.00) | 1.00 (0.99–1.00) |
| PhoWhisper-tiny | hqq4 | 1.01 (0.99–1.04) | 1.00 (0.98–1.03) |
| PhoWhisper-base | hqq4 | 1.03 (1.01–1.06) | 1.02 (1.00–1.05) |
| PhoWhisper-small | hqq4 | 1.01 (0.98–1.04) | 1.01 (0.99–1.04) |
| **Average of 3** | hqq4 | 1.02 (1.00–1.03) | 1.01 (1.00–1.03) |
