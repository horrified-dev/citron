**MacOS port is available in the [macOS](https://github.com/kazuho/citron/tree/macOS#readme) branch.**

# Citron

Citron is a Ruby inference engine designed for long contexts and agentic work on a single Radeon RX 7900 XTX. It also runs on a 16 GB Radeon RX 9060 XT by [keeping rarely used experts in system memory](#boards-with-less-memory). It targets Qwen4-35B-A3B in the GSQ-RCO-IQ3_XXS quantization and defaults to a **256K-token context** (262,144 tokens shared by the prompt and response).

At commit `96819db`, Citron achieved the following throughput (tokens/s) with 65,024-token prompts in its default 256K window.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English | 4,556.2 | 180.27 | 4,558.2 | 234.54 |
| Python | 4,554.2 | 176.85 | 4,542.9 | 303.25 |

[Benchmark details, near-full-window results, comparisons with llama.cpp and Strata, and reproduction commands](benchmark.md)

[Where the 16 GB Radeon RX 9060 XT stands on short chats, measured before and after each change](bench.md)

## Build

Install Ruby and its development headers, Rake, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc`, SPIR-V Tools, Git LFS, and `unzip`. The chat UI also requires the Ruby `webrick` gem.

From the checkout, build Citron with the following commands:

```sh
git submodule update --init
rake
```

Download the GSQ-RCO model files from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and save with the names below:

| Download | Save as |
| --- | --- |
| [IQ3_XXS model (15.5 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` |
| [Shared Q8_0 n-gram table (21.8 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` |

Citron also supports [Unsloth's UD-IQ4_XS or UD-Q4_K_M files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).

Set `model` to the path of the first shard. Citron finds the second shard in the same directory. `CITRON_TABLE=/path/to/file.gguf` makes it read the n-gram table from another file instead, such as the Q8_0 table beside a model that ships a smaller one; the second shard must still be there, because llama.cpp, which reads the vocabulary, opens it.

`diagnostics/engram` makes such table files from the safetensors checkpoint: `diagnostics/engram extract CHECKPOINT_DIR table-BF16.gguf` writes the table exactly as it is there (41 GB), and `diagnostics/engram quantize table-BF16.gguf table-Q5_1.gguf Q5_1` writes it at Q8_0, Q5_1 or IQ4_NL with ggml's quantizers, a chunk of rows at a time. Its Q8_0 and IQ4_NL tables are, byte for byte, the ones that unsloth's quantizations carry. The table's rows are 128 values wide, so the K quantizations, whose blocks hold 256 values, cannot store it; that is why the Q6_K models carry the Q8_0 table.

```sh
model=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
```

### Optional DFlash2 Drafter

For speculative decoding, download gufo-org’s BF16 GGUF conversion of RadixArk’s Qwen4-35B-A3B drafter. [Download the BF16 GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/resolve/66d7eb473e4a26ce6331e7cf78a2551b439e341a/Qwen4-35B-A3B-DFlash2-BF16.gguf) · [Original RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

From the download directory, use llama.cpp’s `llama-quantize` to convert the drafter to Q8_0 while keeping its selector tables in BF16.

```sh
draft_gguf="$PWD/Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
llama-quantize --tensor-type 'selector_.*=bf16' Qwen4-35B-A3B-DFlash2-BF16.gguf "$draft_gguf" q8_0
```

Add `--draft "$draft_gguf"` to either Citron command below to enable DFlash2.

The Q8_0 file made this way is also [on the Hub, ready-made](https://huggingface.co/pinkpink96/Qwen4-35B-A3B-MTP-DFlash2-GGUF), and `./setup.sh` downloads it.

Citron also reads the drafter in BF16, and in Q6_K, Q5_K or Q4_K (for example `llama-quantize --tensor-type 'selector_.*=bf16' ... Q4_K_M`). The selector tables must stay in BF16 in every case; they are read from system memory. On an RX 9060 XT with the Q4_K_M model, over nine runs each of 350 tokens, the Q4_K_M drafter decoded 94 tokens per second with 44% of its draft tokens accepted, Q8_0 90 with 41%, and BF16 85 with 40%. Single runs differ by more than Q4_K_M and Q8_0 do, so those two draft equally well as far as this shows; Q4_K_M takes 0.12 GiB less device memory than Q8_0, and BF16 0.24 GiB more.

To convert RadixArk’s checkpoint yourself, `diagnostics/convert-dflash2 CHECKPOINT_DIR --target-model-dir QWEN4_DIR --outfile Qwen4-35B-A3B-DFlash2-BF16.gguf` writes the BF16 file with llama.cpp’s converter. Its tensors are the same, bit for bit, as those of gufo-org’s file.

### Optional MTP Drafter

Qwen4-35B-A3B carries a multi-token prediction (MTP) block: one more layer that reads the trunk's hidden state and predicts the token after the next. Citron can draft with it instead of DFlash2. Pass `--draft` a Qwen4 GGUF that contains the block (`blk.40.nextn.*`), which may be the model file itself or a file holding only the block.

Some GGUF conversions carry an older version of the block that drafts worse (llama.cpp accepted 60% of its draft tokens on a test prompt, against 83% with the current block), so export it from the current checkpoint with llama.cpp:

```sh
python deps/llama.cpp/convert_hf_to_gguf.py /path/to/Qwen4-35B-A3B --mtp --outtype bf16 --outfile mtp-bf16.gguf
llama-quantize --tensor-type 'hc_.*=q8_0' --tensor-type 'indexer\..*=q8_0' --tensor-type 'ffn_.*=q4_k' \
  --tensor-type 'attn_(q|k|v|output)\.=q4_k' --tensor-type 'eh_proj=q4_k' \
  mtp-bf16.gguf mtp-Qwen4-35B-A3B-Q4_K.gguf Q4_K_M
```

Exports of the current block made this way, in this Q4_K mixture and in Q8_0, are in [the same repository](https://huggingface.co/pinkpink96/Qwen4-35B-A3B-MTP-DFlash2-GGUF), and `./setup.sh` downloads them.

The block needs about 0.8 GiB of board memory at a 256K-token context. It cannot be combined with the three-pass adapter. Three environment variables tune it:

| Variable | Default | Meaning |
|---|---:|---|
| `CITRON_MTP_STEPS` | 7 | Most tokens drafted per round |
| `CITRON_MTP_SURVIVAL` | 0.45 | Stop drafting when the chance that the whole draft is accepted falls below this |
| `CITRON_MTP_VOCABULARY` | 65536 | Draft only among the first token IDs (a multiple of 256). Raise it, e.g. to 98304, for Chinese, Japanese or Korean text |

Measured on a Radeon RX 9060 XT serving the UD-IQ3_XXS model with a 262,144-token context, one run each, in tokens per second:

| Request | DFlash2 | MTP |
|---|---:|---:|
| Short code, greedy | 164 | 135 |
| Short prose with reasoning | 98 | 104 |
| Follow-up turn | 112 | 108 |
| Short Swedish prose | 59 | 63 |
| 49K-token document, summary | 106 | 136 |
| 49K-token document, follow-up | 160 | 213 |
| 243K-token document, question | 106 | 106 |
| 243K-token document, follow-up | 91 | 95 |
| Prefill of the 49K-token document | 1046 | 1274 |
| Prefill of the 243K-token document | 1448 | 949 |

### Drafting from the conversation

With either drafter, Citron also drafts from the conversation itself. When the end of the reply repeats an earlier passage (an edit of code that the prompt holds, a quotation), the tokens that followed that passage are proposed as they stand, and the drafter sits the round out. The target checks them as it checks any draft, so the output keeps its distribution. A copy is not always the better draft, so matches are sorted by their length into three classes, and a class drafts only while its rounds emit tokens no slower than the drafter's own.

A drafter's round checks at most eight tokens. A copied passage is cheap to propose at any length, so a match of twelve tokens or more that goes on for fifteen is checked sixteen rows wide: the rows share one pass over the dense weights, where two rounds of eight would each make one. Such a round takes about 1.65 times as long as one of eight rows on a 9060 XT (1.8 times with Q4_K_M, whose experts are partly in system memory), so the lookup times both widths and drafts at the one that is expected to emit more tokens a second, given how often its copies have been accepted.

On a 9060 XT, rewriting a 1,897-token file with one identifier renamed, and rewriting it once more, ran at these tokens per second:

| Model and drafter | Request | No lookup | Eight rows | Sixteen rows |
|---|---|---:|---:|---:|
| Q4_K_M, MTP | Rewrite | 140 | 159 | 178 |
| Q4_K_M, MTP | Again | 180 | 226 | 258 |
| GSQ-RCO-IQ3_S, DFlash2 | Rewrite | 269 | 293 | 331 |
| GSQ-RCO-IQ3_S, DFlash2 | Again | 302 | 330 | 379 |

Replies that copy nothing are unaffected. `CITRON_PROMPT_LOOKUP=off` leaves every round to the drafter, and `CITRON_PROMPT_LOOKUP=narrow` keeps the lookup to eight rows.

### Optional three-pass adapter

Download Jason Titus’s [three-pass adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/1574631bdf25566d969a65292cc41234da4228c8/mlx/default_t3/loop_adapter_mlx.safetensors) and pass its path with `--looped /path/to/loop_adapter_mlx.safetensors`. Add `--draft "$draft_gguf"` to use DFlash2 with the three-pass target.

## Using Citron

### Setup

`./setup.sh` leads through six pages and writes a run script for this machine, such as `run_qwen4_35b_a3b_ud_iq3_xxs.sh`:

1. **Model.** The Qwen4 GGUFs in `models/`, in the folders its links point to, and in the folders that `CITRON_MODELS` lists (separated by colons). A model's second shard is its n-gram table. Every quantization can also read the table at another precision (Q8_0, BF16, Q5_1 or IQ4_NL), so when the model's folder holds more than one you choose, and the run script then sets `CITRON_TABLE`. Such a table may be the second shard of a neighbour or a file of its own with `engram` in its name. A model without a second shard borrows a neighbour's through links in `models/`.
2. **Context size**, from 131K tokens to the model's limit.
3. **Images**: off, or a vision projector with its encoder on the CPU, on the GPU, or on the GPU from system memory.
4. **Drafter calibration.** Setup keeps the drafters in `draft/`. Those that are not there yet (the MTP block in two sizes and the DFlash2 drafter in three, 4.6 GiB together) come from [a repository on the Hugging Face Hub](https://huggingface.co/pinkpink96/Qwen4-35B-A3B-MTP-DFlash2-GGUF); a download that stops is continued by the next run, and each file is checked against its SHA-256. Each usable drafter file in `draft/`, in `exp/` or beside the model, and no drafter, then serves the same three requests with the settings so far. Allow about half a minute for each. The fastest is recommended and the choice is yours: every drafter that ran is listed with its speed, and a larger file that was not timed, because the board is short of memory, is timed when you choose it.
5. **Expert map**, on a board that cannot hold every expert. The model answers ten everyday requests, Citron counts which experts it routes to on those answers and on text from this machine (and from a folder of yours, if you name one), and the least used ones become the ones in system memory. The map is kept only if it beats the shipped one on samples it has not seen. This takes about four minutes. A new map can change which drafter is fastest. If you took the recommended drafter, setup times the runner-up again, and asks before it changes anything when that one is now more than 5% faster.
6. **Run script.** It records the choices and what was measured, and starts the server; `LISTEN` sets its address.

Pages four and five need the board to themselves, so setup offers to stop a running Citron server first. Without the board it writes the script from your choices alone.

### Starting it by hand

Start the OpenAI-compatible endpoint at `http://127.0.0.1:8080/v1`.

```sh
bin/citron --listen --model "$model"
```

Use that base URL in your client. Get the model ID from `GET /v1/models` and send messages to `POST /v1/chat/completions`. For browser access, open the [bundled chat UI](http://127.0.0.1:8080/).

The server loads the model as it starts and prints `citron: ready` when it has; a request sent before that waits for it.

To listen on another port, use `--listen 9000`. A port alone binds to loopback. Use `--listen HOST:PORT` to choose an address. The API accepts requests without authentication.

Reasoning defaults to `high`. Use `--reasoning off|low|high|xhigh` to change it. Both decoders use the [sampling defaults recommended by Unsloth](https://unsloth.ai/docs/jp/moderu/qwen4), including temperature 1.0 with reasoning on and 0.7 with reasoning off. See `bin/citron --help` for all options.

The server draws a new seed for each request, so the same prompt is answered differently each time; the seed is in the line the server prints for the request. A request repeats an answer by sending that `seed`, and `--seed N` pins one for every request that names none. A `seed` of -1 asks for a new one.

A request may set its own temperature, top-k, top-p, penalties and reasoning effort, and the loaded model serves all of them: its output stage always ranks the 64 likeliest tokens and reads the two penalties with each request, so a change of settings does not load the model again. For the same reason the server splits every prompt into batches the same way, whichever request came first.

### Cached Conversations

The server keeps the conversation it last read on the board and parks up to three more in system memory (`--cache-sessions`, `--cache-ram`), so a request reads only the tokens that its conversation gained. The states that a conversation carries from token to token can only be restored where they were saved, which is every 8,192 tokens and at the end of the last prompt. Conversations of one client share their instructions, though, and those rarely end at such a multiple: without more, every new chat reads its system prompt again, from the multiple before its end. The server therefore also saves the states where the first turn after the system turns begins, and wherever a request leaves the cached conversation 256 or more tokens past a saved place, and keeps the last three such places. On a 9060 XT with Q4_K_M, a new chat over the same 5,007-token system prompt took 0.19 to 0.24 seconds to read instead of 3.85, with the same answer as when read from scratch.

`--cache-file FILE` keeps the conversations from one run to the next. The server writes them when it stops (up to 4 GiB, readable by its user only: the file holds the tokens of the conversations) and reads them when it loads the model, if the file comes from the same model files, drafter, context size, code and shaders. After a restart, a 11,875-token chat continued with the 70 tokens of its next turn read in 0.35 seconds; the file was 775 MiB for three conversations, and stopping took two seconds. The run scripts that `./setup.sh` writes pass a file under `~/.cache/citron`; start one with `SESSIONS=off` to keep nothing, or with `SESSIONS=FILE` to keep it elsewhere.

### Reasoning of Earlier Turns

Qwen4 reads its own earlier reasoning: its tokenizer keeps the think block of every earlier assistant turn (`preserve_thinking`, on by default). Many clients return an assistant turn without it. The model then reads a history in which it never reasoned, and may follow it, closing the think block at once and reasoning in its answer instead.

The server therefore remembers the turns that it generates, each as the tokens it was generated as (up to 64 MiB), and puts a turn back into the prompt when a client returns it without its reasoning or with the reasoning it was sent. It knows a turn by the conversation before it and by the turn's text and calls, so a turn that a client edited, or returns with other reasoning, is read as the client sent it. A turn that returns token for token continues the rows on the board, and the request reads only what follows it. Text does not do that: one think block of 51,431 tokens, tokenized again from its text, came back 8 tokens shorter and differed from token 765 on.

With a client that returns turns without their reasoning, six short agent runs on a 9060 XT with Q4_K_M had an empty think block in 21 of 35 turns before this and in 13 of 34 with it. Before, the model also wrote each of its four final tool calls without the parameter mark, so that the call arrived as text; with it, all three arrived as calls, as did the three of a client that returned the reasoning itself.

`--no-preserve-thinking`, or `"chat_template_kwargs": {"preserve_thinking": false}` in a request, keeps reasoning only from the last user turn on, as the tokenizer's option does. That saves context, and reads the turns of the task before again when the next user message arrives. With `--cache-file FILE` the turns are kept in `FILE.turns`, readable by its user only.

### The Tokens of a Chat

The server tokenizes a chat as Qwen4's own tokenizer does: in pieces, and it reads control tokens only in the marks of the protocol, never in the text of a message. A message may therefore say `<|im_end|>` or `<think>`, as source code and logs do, and is read as the text it is. Tools and argument values are written as Python's `json.dumps` writes them, with a space after each comma and colon, and an assistant message may name its reasoning `reasoning_content` or `reasoning`. On 16 test conversations of 33,752 tokens, among them an agent run over source files and text made to break it, the token ids are those of the encoder that ships with the checkpoint (`encoding_qwen4.py`); one pass over the whole text of the agent run differed from it in one token of 7,299.

### Images

With `--listen`, add `--mmproj mmproj-F16.gguf` (the Qwen4 vision projector from a GGUF repository of the model) to accept images. The chat UI then offers image upload, and the API takes OpenAI-style `image_url` content parts holding base64 `data:` URLs. Without the option Citron stays text-only.

llama.cpp's image library encodes each image, by default on the CPU: that takes no board memory but one second for a small image and 11 to 15 for the largest. Add `--mmproj-gpu` to encode on the GPU through llama.cpp's Vulkan backend instead, which takes 0.1 to 1 second on a Radeon RX 9060 XT and holds about 1.1 GiB of board memory; on a board that offloads experts, that many more of them move to system memory, and with Q4_K_M there text decoded at 94 tokens per second instead of 100. `--mmproj-gpu=system` is between the two: the board computes, but the encoder's weights and buffers stay in system memory and cross the bus. The largest image then takes 4 to 5 seconds, and the board's memory stays with the model. An image costs one token per 32×32 pixels, up to about 2,100 tokens. The model reads the patches as it reads tokens, each at its row and column, and a cached prompt keeps its images across turns. The option cannot be combined with the three-pass adapter.

### Fixing Language Mixtures

Use `--langfix` to reduce unintended language switching in the answer. Citron skips the correction inside `<think>…</think>`. [Qwen4 LangFix](https://github.com/yi-sudo/qwen4-langfix)

### Raising the Reasoning Temperature
[@raspy135 reported](https://x.com/raspy135/status/2129447779777015836) that a higher temperature during reasoning improved Qwen4’s scores on GPQA Diamond and AIME 2024. Try `--reasoning-temperature 0.9 --temperature 0.6`.

### Boards with Less Memory

Citron also runs on the 16 GB Radeon RX 9060 XT. The model and a 256K-token context do not fit there, so Citron keeps the least-used experts in system memory and leaves the rest on the board. It measures the board's free memory at startup, moves only as many experts as needed, and reports the amount:

```
prompt batch: 2048 tokens wide; 4096 would keep 228 more experts, 0.6% of profiled routing, in system memory
context offload: the first 8192 of 262144 tokens in device memory and more as a conversation grows, the rest (2.573 GiB) in system memory
expert offload: 1974 experts (2.587 GiB) in system memory, 2.3% of profiled routing, following each conversation
```

The attention cache of the context goes first, because the part of it that no conversation has reached yet costs nothing in system memory. The cache of the first 8,192 tokens starts on the board. When a conversation grows past that, Citron exchanges the memory behind the next 8,192 tokens of cache with that of the least-used experts still on the board, so the tokens in use always have their cache there, and three shorter prompts in a row return the memory to the experts. Nothing is allocated for an exchange and results do not depend on where a page lives. On the 9060 XT with a 262,144-token context, the MTP drafter and the image encoder on the board, and 32,768 tokens on the board to start with, this left 2,590 experts in system memory where 4,434 were before, and eight requests decoded 9% to 27% faster with the same seeded output. Most chats are far shorter than that: starting from 8,192 tokens keeps another 139 experts of a Q4_K_M model on the board, and twenty short chats decoded 1.4% faster.

The experts on the board also follow the conversation. The usage map can only say which experts a mixed corpus needs least; one conversation needs fewer of them, and other ones. So Citron counts which experts each decoded row routes to, and every 256 rows the most used experts in system memory trade places with the least used ones on the board, within their group of layers. What the model writes says most about what it writes next: a prompt counts for 64 rows however long it is, the usage map for 128, and both give way as rows are decoded. An exchange passes both sides through 32 MiB of board memory that the groups share, allocates nothing else, and changes no result. On the 9060 XT with the 23 GiB UD-Q4_K_XL model, a 131,072-token context and the DFlash2 drafter, which leaves about 4,700 of the 10,240 experts in system memory, ten requests on three subjects decoded at 87 to 110 tokens per second instead of 76 to 87, with the same seeded output; the 36 rearrangements moved 5.8 GiB in 1.7 seconds. Seven requests around two 65,000-token prompts decoded at 71 to 97 tokens per second instead of 70 to 81. `CITRON_EXPERT_FOLLOWING=off` keeps every expert where the map put it.

The GPU reads those experts over PCIe from pinned system memory, so keep that much RAM free. The n-gram table stays memory-mapped from disk as before. The order comes from `lib/citron/qwen4-expert-usage.bin`, which counts how often each expert was routed to over a corpus of mostly technical prose and code.

Which experts move matters, because a read from system memory is far slower than one from the board, and the percentage in that line is measured on the map's own corpus. On a 9060 XT with 4,199 experts moved (a 262,144-token context, the MTP drafter and the image encoder on the board), the shipped map sent 27% of the expert reads of everyday answers to system memory. A map that `./setup.sh` made from the model's own answers and local text sent 16% of them there, on samples it had not seen, and three unrelated requests ran at 92 tokens per second instead of 77. To count over text by hand, run `diagnostics/expert-usage "$model" usage.bin 4096 FILE...` (it reads up to 4,096 tokens of each file and needs the board to itself) and point `CITRON_EXPERT_USAGE` at the result.

Prompts are read with different kernels on such a board. The cooperative-matrix expert kernel that suits Q4_K, Q5_K, Q6_K, IQ4_XS and Q8_0 experts on the board loads its weights in small steps, and from system memory each step waits on the bus: with 4,133 experts of a Q4_K_M model there, a 2,048-token batch took 4.5 times as long in that kernel as in the segment kernel. Citron therefore builds its graphs with the segment kernel once more than one expert in fifty is in system memory. A batch also pays for every expert it routes to, however few rows use it, so the end of a prompt is read in at most one batch of each width from 2,048 down to 16 tokens, and fewer than 16 single rows. On a 9060 XT with Q4_K_M (4,618 experts in system memory, a 131,072-token context, the MTP drafter), the two changes took a 1,552-token prompt from 5.3 to 1.3 seconds and a 22,805-token one from 908 to 1,776 tokens per second.

The bus also sets the width of a batch. Every GiB of experts in system memory costs a batch about 29 ms on a 9060 XT, whatever its width, so a wider batch costs less per token, provided that its kernels keep what they reread in the board's cache. Three of them did not: the hyper-connection gates, the dense projections and the DeltaNet update each walk the rows of the whole batch once for every tile of their output, and past 1,024 to 2,048 tokens those rows no longer fit. They now finish a block of tokens before they start the next (a tile of 128 for the gates, 2,048 tokens for the projections, 1,024 for the update), which changes the order of the work and not one bit of the result. A board that keeps experts in system memory then reads prompts 4,096 tokens at a time. On a 9060 XT with Q4_K_M (4,785 experts in system memory, a 131,072-token context, the MTP drafter, the projector on the GPU), a 22,204-token prompt went from 1,651 to 1,925 tokens per second and a 3,674-token one from 2.51 to 2.17 seconds. Prompts under about 2,000 tokens take as long as before: a batch that narrow is mostly the bus.

The width has a price of its own. Its scratch is 0.3 GiB of board memory, which on that setup holds 162 experts with 1.1% of the profiled routing, and twenty short chats decoded 2% slower for it. A server writes far more than it reads, so it builds both plans and compares them: where the wider batch would move more than a thousandth of the profiled routing to system memory, it reads 2,048 tokens at a time and says so when it starts (the 22,000-token prompt then reads at 1,737 tokens per second). `CITRON_PROMPT_BATCH=4096` names the width instead. A single run from the command line keeps the wide batch.

The server also lets the last batch of a prompt be partly filled, because one wide batch costs less than several narrow ones: 447 tokens go through one 512-token batch instead of four batches and fifteen single rows. The rows after the last token repeat it at its position, and the kernels that carry state from one batch to the next (the convolution histories, the DeltaNet state, the pooled index keys, the attention cache and the MTP block's carry) stop at the last real row, so what is left behind does not depend on those rows; replacing them with unrelated tokens left every saved state and every later candidate list identical. On the same board and model, reading 447 tokens took 0.39 seconds instead of 0.79, 747 tokens 0.62 instead of 0.99 and 1,700 tokens 1.14 instead of 1.37. Through the server the first prompt on a new subject costs more, because the experts trade places when it ends: a 445-token one took 0.85 seconds instead of 1.41, and the same text under another heading 0.44. A different split of a prompt rounds differently, so answers may differ in near ties from those of exact batches; `CITRON_PROMPT_PADDING=off` reads exact batches only. Command-line mode and the three-pass adapter always do.

Set `CITRON_HOST_EXPERTS` to a size in GiB to move a fixed amount, or to `off` to keep every expert on the board. A smaller `--context-size` also reduces the amount. `CITRON_RESIDENT_CONTEXT` sets the context that starts on the board in tokens, or keeps all of it there with `all`; `CITRON_RESIDENT_GROWTH=off` keeps that part from growing, and `CITRON_RESIDENT_LOG=1` reports each change and each rearrangement of the experts.

### Command-line Mode

Without `--listen`, Citron reads a prompt from stdin and writes its response to stdout.

```sh
echo 'What is the purpose of HTTP caching?' | bin/citron --model "$model"
```

## Frequently Asked Questions

### Any plan to support other models or video cards?

No. But you can fork the repository and have an AI agent adjust the code.

Citron takes a minimalist approach. It is easy for the agents to vibe code support for new models or GLSL shaders optimized for each deployment.
