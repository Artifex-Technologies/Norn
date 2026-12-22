<p align="center"><img src="docs/icon.png" width="128" alt="Norn icon"></p>

# Norn

[![License](https://img.shields.io/badge/license-MPL--2.0-blue.svg)](LICENSE)

Quick decisions about a text, with probabilities, on the CPU: yes/no questions, a choice among options, a level on a scale.
Norn runs jevos, a small decision model (about 0.9 billion parameters), and answers in jev's wire format. It is meant as one
decision service for Heimdall, Sarina and Icarus.

## What it does

A request has a text (`state`) and named questions:

```json
{"state": "The engine idles rough when warm and the check engine light shows P0301.",
 "questions": {
   "misfire": {"type": "noul", "instructions": "Does this describe a misfire?"},
   "system":  {"type": "choice", "instructions": "Which system should be checked first?",
               "criteria": {"ignition": "spark plugs, coils", "fuel": "injectors, pump", "brakes": "pads, rotors"}},
   "urgency": {"type": "score", "instructions": "How urgent is this?", "criteria": ["low", "medium", "high", "critical"]}}}
```

- `noul`: P(yes).
- `choice`: each option asked against the others as a yes/no question; the answers normalized to one distribution, the most
  probable option and a confidence.
- `score`: "this level or higher?" for each level above the lowest, made monotonic, a distribution over the levels, the
  expected level and a confidence.

A request is read in the order it was written, as jev reads it: a choice's options are asked in that order.

The prompt layout, the answer tokens ("0" and "1") and how yes/no answers become a choice or a score follow jev
(see NOTICE). All the questions about one text share the start of their prompts, so the model reads the text once.

Norn gives probabilities and decides nothing: thresholds, and what follows from an answer, are the caller's code. The
request and answer shapes, the limits, the errors and the rules for callers are in [docs/CONTRACTS.md](docs/CONTRACTS.md).

## How it runs

`norn` is one small Rust program (its only crates are `serde_json`, the `serde_core` it is built on, and `libc`). The
model runs in llama.cpp's `llama-server` (the package `llama-cpp`), which Norn starts when a request needs it: on the
CPU only, offline, on a Unix socket in a folder only my account can enter. Each answer is limited to "0" or "1" by a
grammar, and P(yes) is read from the probabilities the server returns for those two tokens. After a minute without a
request Norn stops the server, so nothing stays in memory.

The model is `jevos-v4-q8_0.gguf` (about 0.9 GB) from [feder-cr/jev](https://huggingface.co/feder-cr/jev). It is never
part of this repository and Norn never downloads it: `norn fetch` prints the address, the publisher's SHA-256, where
the file goes (`~/.local/share/norn/models/`, or `$NORN_MODEL`), and the `curl` and `sha256sum` commands.

```sh
norn fetch                                   # where the model is, its checksum, the commands that fetch and check it
norn serve                                   # the service on $XDG_RUNTIME_DIR/norn/norn.sock (--socket PATH, --idle SECONDS)
echo '{"state": "The sky is clear and blue today.", "questions": {"blue": {"type": "noul", "instructions": "Is the sky blue?"}}}' | norn ask
norn ask --direct --file request.json        # without the service: a model server of its own for this one request
norn bench                                   # the latency case below: 3 warm-ups, 20 timed runs, the median
norn bench --requests R.jsonl --answers A.jsonl   # each request timed once and compared with the recorded answer
```

The service speaks one JSON request per line and one JSON answer per line. As a user unit it is started by its socket
and ends itself when idle (the units run `/usr/bin/norn`):

```sh
install -Dm644 packaging/norn.socket packaging/norn.service -t ~/.config/systemd/user/
systemctl --user enable --now norn.socket
```

## Build and test

```sh
cargo build --release                        # target/release/norn
cargo test                                   # offline: no model and no llama-server needed
cargo test --lib -- --ignored                # where llama-cpp is installed: its --help lists every flag Norn passes
```

The tests run the real program against a stand-in for `llama-server` (`examples/standin-llama-server.rs`), which
answers from a script: a server that dies, hangs or answers nonsense, requests over every limit, the idle stop, the
socket's permissions, and the start by a passed socket. The stand-in also lets me try the service without the model:

```sh
echo '{"yes": [["Is the sky blue?", 0.99]]}' > /tmp/script.json
NORN_LLAMA_SERVER=target/debug/examples/standin-llama-server NORN_MODEL=/tmp/script.json target/debug/norn serve
```

## Measurements (2026-11-21, ThinkPad X1 Yoga Gen 8, i7-1365U, 12 threads)

One request: a text of 177 tokens with three questions (a yes/no, a choice of three, a score of four, which Norn asks
as seven yes/no prompts), median of 20 after 3 warm-up runs. This is the request `norn bench` times.

| Engine | Median |
| --- | --- |
| jev's own binary (OpenVINO INT8) | 704 ms |
| llama.cpp's `llama-server` (the same GGUF, the prompts in one request, answers limited to "0" or "1") | 325 ms |
| Candle's quantized llama in Rust (8 threads, built for the CPU), Norn's first engine | about 4,300 ms |

Candle was correct but 13 times slower than llama.cpp's server, so it left the tree and `llama-server` is the engine.

Answers against jev's binary on 50 fixed requests (yes/no, choices, scores; the largest difference in each request's
probabilities): median 0.003, 90th percentile 0.019, 45 of 50 within 0.02, the largest 0.078 (a choice of four). The two
8-bit formats (OpenVINO INT8 and GGUF q8_0) round differently. Candle and llama.cpp gave the same answers on the same GGUF.
When this was measured Norn asked a choice's options in the order of their names; jev asks them as the request wrote
them, and so does Norn now, so a choice written in another order was not the same prompt in the two.

Simple checks: "The sky is clear and blue today." gives P(yes) 0.99 for "Is the sky blue?" and 0.03 for "Is it raining?";
a rough idle with P0301 chooses ignition at 0.94.

These are the laptop's numbers. The desktop's are measured with `norn bench` (the latency case, and
`--requests`/`--answers` for the comparison with recorded answers).

## Known limitations

- The model answers one request at a time (the connections take turns). A request whose caller closed its connection
  before its turn is skipped; one the model has started on is finished, even when its caller stopped waiting.
- The first request after an idle minute waits for the model to load.
- Norn's own share of a request (the two calls to the model server and the JSON) is about 0.3 ms through the service,
  measured against the stand-in server with a release build; everything else is the model.

## Notices

The parts ported from jev keep their MIT notice (NOTICE).
