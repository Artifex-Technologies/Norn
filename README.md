<p align="center"><img src="docs/icon.png" width="112" alt="Norn icon"></p>

<h1 align="center">Norn</h1>

<p align="center">Ask a question about a text and get a probability back, in a third of a second, on the processor alone.</p>

<p align="center">
  <a href="#try-it">Try it</a> ·
  <a href="docs/DETAILS.md">How it works</a> ·
  <a href="docs/CONTRACTS.md">For callers</a>
</p>

<p align="center"><a href="LICENSE"><img src="https://img.shields.io/badge/license-MPL--2.0-blue.svg" alt="License"></a></p>

Norn is the quick-decision service for [Heimdall](https://github.com/Artifex-Technologies/Heimdall),
[Sarina](https://github.com/Artifex-Technologies/Sarina), and [Icarus](https://github.com/Artifex-Technologies/Icarus). It runs jevos, a
small decision model, and nothing leaves the computer. **Norn gives probabilities and decides nothing:** what follows from an answer is up
to the program that asked.

## What you can ask

| Kind | The question | The answer |
| --- | --- | --- |
| `noul` | Is it so? | how likely *yes* is |
| `choice` | Which of these? | a probability for each option |
| `score` | How much, on this scale? | a probability for each level, and the expected one |

```json
{"state": "The engine idles rough when warm and the check engine light shows P0301.",
 "questions": {
   "misfire": {"type": "noul", "instructions": "Does this describe a misfire?"},
   "system":  {"type": "choice", "instructions": "Which system should be checked first?",
               "criteria": {"ignition": "spark plugs, coils", "fuel": "injectors, pump", "brakes": "pads, rotors"}},
   "urgency": {"type": "score", "instructions": "How urgent is this?", "criteria": ["low", "medium", "high", "critical"]}}}
```

This one chooses the ignition, at 0.94.

## Try it

You need Rust and llama.cpp (`llama-cpp` on Arch). Norn never downloads the model, about 0.9 GB: `norn fetch` prints where it is, its
checksum, and the commands to get it.

```sh
cargo build --release && export PATH="$PWD/target/release:$PATH"
norn fetch
echo '{"state": "The sky is clear and blue today.", "questions": {"blue": {"type": "noul", "instructions": "Is the sky blue?"}}}' | norn ask --direct
```

## Good to know

- **Fast:** three questions about one text take 325 ms on a laptop (ThinkPad X1 Yoga Gen 8).
- **Light:** after a minute without a question the model leaves the memory. The next question waits until it is loaded again.
- One request is answered at a time.

The measurements, the service, the tests, and all [known limitations](docs/DETAILS.md#known-limitations) are in
[How it works](docs/DETAILS.md).

## Notices

The parts ported from jev keep their MIT notice ([NOTICE](NOTICE)).
