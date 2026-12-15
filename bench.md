# Where the 9060 XT stands

How fast Citron writes short chats on one Radeon RX 9060 XT 16 GB, measured the same way before and after a change, so that the next change has something to be held against. [benchmark.md](benchmark.md) has the long-prompt figures for the 24 GB RX 7900 XTX.

## Method

`diagnostics/bench-chat` asks a running server twenty prompts: ten everyday questions and ten small coding tasks of 30 to 55 tokens, which are listed in the script.

- Each prompt is a new chat with the server's own sampling settings and reasoning on, a seed of its own, and at most 500 tokens written.
- A rate is all tokens written over all the time spent writing them. Loading the model and reading the prompt are not part of it.
- Most replies reach the 500-token limit while the model is still reasoning, so this measures writing speed and says nothing about the answers.
- An engine repeats its replies from one pass to the next. Two engines agree on only some of them (see [Limits](#limits)), so each comparison also gives the rate over the replies that came out the same on both.
- Compare engines by alternating their passes in one session, after one pass that is not counted, as the second session below does. The same engine measured hours apart differs by up to 2%.

To add a row, start a server on a spare port and run the script against it:

```sh
SESSIONS=off LISTEN=127.0.0.1:9932 ./run_<model>.sh &
diagnostics/bench-chat http://127.0.0.1:9932
```

## Setups

Radeon RX 9060 XT 16 GB (RADV, Mesa 26.3.1), Linux 7.3.5, Ryzen 9 5950X, 32 GB of RAM. Both setups are run scripts written by `./setup.sh`, with a 131,072-token context, the image encoder on the GPU (`--mmproj-gpu`, 1.1 GiB of board memory) and an expert usage map made by setup.

| | Model | Drafter | n-gram table |
| --- | --- | --- | --- |
| Q4_K_M | Qwen4-35B-A3B UD-Q4_K_M | MTP block, Q4_K | Q8_0 |
| IQ3_S | Qwen4-35B-A3B GSQ-RCO IQ3_S | DFlash2, Q8_0 | Q8_0 |

## Short chats, tokens per second

Yesterday's engine is `3953094` (14 December 2026). The engine of 15 December before this file was added is `2a41737`; the last column is the commit that adds this file.

First session, two passes of each engine:

| Setup | Prompts | `3953094` | `2a41737` | Change |
| --- | --- | ---: | ---: | ---: |
| Q4_K_M | everyday | 90.1 | 88.9 | −1.3% |
| Q4_K_M | coding | 116.9 | 110.9 | −5.1% |
| Q4_K_M | all 20 | 102.2 | 99.1 | −3.1% |
| IQ3_S | everyday | 130.2 | 130.5 | +0.2% |
| IQ3_S | coding | 188.7 | 187.7 | −0.6% |
| IQ3_S | all 20 | 154.8 | 154.7 | −0.1% |

On the replies that both engines wrote word for word, `2a41737` was 1.8% slower on Q4_K_M (9 of 20) and 1% to 4% slower on IQ3_S (7 of 20, three passes).

Second session, two alternating passes of each engine:

| Setup | Prompts | `3953094` | This commit | Change |
| --- | --- | ---: | ---: | ---: |
| Q4_K_M | everyday | 90.0 | 91.6 | +1.7% |
| Q4_K_M | coding | 116.7 | 115.0 | −1.5% |
| Q4_K_M | all 20 | 102.1 | 102.3 | +0.2% |
| Q4_K_M | the 9 identical replies | 107.4 | 108.8 | +1.3% |
| IQ3_S | everyday | 129.0 | 132.9 | +3.0% |
| IQ3_S | coding | 187.3 | 190.9 | +1.9% |
| IQ3_S | all 20 | 153.6 | 157.5 | +2.5% |
| IQ3_S | the 7 identical replies | 149.6 | 153.2 | +2.4% |

The passes were 101.9 and 102.2 against 102.3 and 102.4 on Q4_K_M, and 153.8 and 153.4 against 156.0 and 159.0 on IQ3_S. Each of the nine identical Q4_K_M replies was faster, by 0.6% to 2.1%. The coding column of Q4_K_M is down because of one prompt, the Rust Fibonacci function, to which the two engines sample different replies: 128 tokens/s on yesterday's and 109 on this one. It was the same at `7833fdf` with a 2,048-token batch (109) and at `2a41737` with drafting from the conversation off (106).

## What moved the numbers

On this board the speed of writing follows the number of experts that fit on it. Experts in system memory, with their share of the profiled routing:

| Setup | `3953094` | `2a41737` | This commit |
| --- | ---: | ---: | ---: |
| Q4_K_M | 4,623 (8.48 GiB, 14.3%) | 4,811 (8.82 GiB, 15.6%) | 4,503 (8.26 GiB, 13.5%) |
| IQ3_S | 884 (1.07 GiB, 0.4%) | 1,193 (1.44 GiB, 0.8%) | 714 (0.86 GiB, 0.3%) |

`7833fdf` made prompt batches 4,096 tokens wide, and the scratch of that width is 0.3 GiB of board memory that experts held before. That commit alone measured 99.5 tokens/s on Q4_K_M, and 101.5 with its batch set back to 2,048. Drafting from the conversation (`b54361b`, `2a41737`) was not the cause: turning it off left the rate at 99.3.

The steps of this commit on Q4_K_M, one pass each:

| Engine | Experts in system memory | All 20 |
| --- | ---: | ---: |
| `2a41737` | 4,811 | 99.2 |
| A server keeps to a 2,048-token prompt batch where the wider one costs routing | 4,649 | 100.6 |
| The cache of 8,192 tokens of context starts on the board, not of 32,768 | 4,510 | 102.0 |
| The groups share one 32 MiB exchange buffer | 4,503 | 102.2 |

## Other figures at this commit

One run each, through the same two run scripts.

Reading a prompt in a new chat with nothing cached:

| Prompt tokens | Q4_K_M | IQ3_S |
| ---: | ---: | ---: |
| 538 | 0.74 s | 0.46 s |
| 776 | 0.90 s | 0.61 s |
| 1,533 | 1.28 s | 0.82 s |
| 2,852 | 1.95 s | 1.51 s |
| 3,621 | 2.34 s | 1.92 s |
| 5,365 | 3.38 s | 2.57 s |
| 7,468 | 4.51 s | 3.53 s |
| 21,840 | 12.57 s (1,737 tokens/s) | 10.33 s (2,115 tokens/s) |

The narrower batch costs Q4_K_M reading speed on long prompts: `2a41737` read 21,903 tokens in 11.61 s, 8% faster, and the engine before `7833fdf` read 22,204 in 13.45 s. IQ3_S reads as fast as with the wide batch (10.34 s). `CITRON_PROMPT_BATCH=4096` brings the wide batch back. The model returned all eight codes planted in each of these prompts, on both setups.

Rewriting a 1,897-token file that is in the conversation, then rewriting it again:

| Setup | `2a41737` | This commit |
| --- | ---: | ---: |
| Q4_K_M | 178, then 258 tokens/s | 191, then 276 tokens/s |
| IQ3_S | 331, then 379 tokens/s | 346, then 418 tokens/s |

Images on Q4_K_M: a 1472×1472 grid of 36 numbers and a 1856×928 grid of 32 were read exactly; a 512×384 grid of 12 came back with 9 right, as on the engines before.

## Limits

- **Two setups, one context size.** Q4_K_XL, the IQ3_XXS models and a 262,144-token context were not measured this way.
- **Replies differ between engines.** Only 9 of 20 (Q4_K_M) and 7 of 20 (IQ3_S) replies are the same text on `3953094` and on this commit. A prompt read in other batches, or draft rows checked in another grouping, rounds differently; a sampler at a near tie then takes the other token, and the reply that follows drafts better or worse. A total over all 20 therefore carries a few percent of chance; the identical replies do not.
- **Every chat is a new subject.** The experts on the board follow a conversation, so later turns on one subject write faster than these first ones.
- **IQ3_S passes vary.** DFlash2 picks its verification width from measured times, and two passes of one engine differ by up to 2%.
