# Norn's contracts with the other repositories

What other projects rely on from Norn, one section each: what it is, who uses it, and where it is defined in the code. A
change to any of these is a cross-repository change: update this file in the same commit, flag the commit `CONTRACT:`,
and tell the other side.

## What Norn is for a caller

Norn answers questions about a text with probabilities, and nothing else: it never decides, allows or refuses anything.
Every caller keeps these rules:

- **Norn gives a probability; the caller's code decides.** Each question has its thresholds in the caller's code. A low
  confidence never acts on its own.
- **A signal, never a permission.** An answer may make something stricter or ask sooner. It never allows what the caller's
  own limits refuse.
- **A text an attacker can write can only raise attention.** Norn reads the text as it is: a text can argue for an answer,
  and it can carry the model's own marks. A decision about such a text may raise a severity or ask a person; it never
  clears an alert or marks anything safe.
- **Logged by the caller**: the question, the probabilities, and what the code did with them.
- **Norn may be absent.** No socket, an error object, or no answer in the caller's own time all mean "no answer": the
  caller goes on as it would without Norn.

## The socket

- **What:** a Unix stream socket at `$XDG_RUNTIME_DIR/norn/norn.sock`, mode 0600, in a folder of mode 0700: only programs
  of the same account reach it. The user unit `norn.socket` holds it and starts `norn.service` (`/usr/bin/norn serve`) for
  the first connection; `norn serve` started by hand makes the socket itself (`--socket PATH` for another place).
- **One service per socket folder:** `norn serve` that makes its socket first takes an exclusive lock (`flock`) on the
  socket's folder, and holds it for as long as it runs. A second `norn serve` for a socket in that folder ends at once
  with 1 and `norn: PATH is taken: another norn serve holds FOLDER`, even when two are started at the same moment; one
  that finds the socket served (by systemd's unit) ends with `norn: PATH is already served`. At its end a service
  removes the socket only if it is still the one it bound. Ended by a signal, it removes nothing: the next one replaces
  a socket nobody answers on.
- **The exchange:** one request per line (a JSON object, UTF-8, ended by a line feed), one answer per line, in the order
  sent. A connection may carry several requests; a caller normally opens one per request. Blank lines are skipped. A
  connection on which no whole line arrives within 5 seconds (from when it is taken, and again after each answer) is
  closed without an answer. That wait is the connection's own: while it is silent, the other connections are served.
  A line that arrives while the model works on another connection's request is read before the wait is checked, so a
  slow request never costs another caller its connection.
- **One at a time, in turns:** the model answers one request at a time. Each connection with a whole request waiting
  gets one answer, in the order the connections were made, before any of them gets a second. Up to 32 connections are
  served at once; more wait in the socket's queue until one is closed.
- **A caller that stops waiting:** a request whose caller has closed its connection before the request's turn is not
  asked at all. Once its turn has come, the request is finished, and only then does the next one start. A caller that
  only ends its sending (`shutdown` for writing) still gets its answer. Each caller sets its own time limit, and
  closes its connection as soon as it has read its answer (or given up).
- **Answers are taken at once:** an answer the connection cannot take without waiting (a caller that sends many
  requests and reads none of their answers) closes the connection.
- **Who uses it:** Sarina is the first caller (which tool sets a message needs). The service is meant for Heimdall and
  Icarus as well.
- **Where:** `src/serve.rs`, `src/paths.rs`, `packaging/norn.socket`, `packaging/norn.service`.

## A request

jev's wire format (`POST /v1/systemone` of [jev](https://github.com/feder-cr/jev), without the HTTP):

```json
{"state": "The engine idles rough when warm and the check engine light shows P0301.",
 "questions": {
   "misfire": {"type": "noul", "instructions": "Does this describe a misfire?"},
   "system":  {"type": "choice", "instructions": "Which system should be checked first?",
               "criteria": {"ignition": "spark plugs, coils", "fuel": "injectors, pump", "brakes": "pads, rotors"}},
   "urgency": {"type": "score", "instructions": "How urgent is this?", "criteria": ["low", "medium", "high", "critical"]}}}
```

On the socket this is one line.

| Key | What |
| --- | --- |
| `state` | The text the questions are about. A string is read as it is (trimmed); any other JSON value is read as JSON. Required. |
| `questions` | An object: a name of the caller's choosing for each question. Required, at least one. |
| `questions.NAME.type` | `"noul"` (yes or no), `"choice"` (one of several options) or `"score"` (a level on a scale). `"noul"` when absent. |
| `questions.NAME.instructions` | The question, in words. When absent or empty: "Does the evidence support a yes?", "Which option fits the evidence best?" or "Which level fits the evidence best?". |
| `questions.NAME.criteria` | For a choice: an object, each option's key with its description (a string; null or empty for none). For a score: a list of the levels from lowest to highest. Not used for a yes/no. |
| `model` | Accepted and ignored (jev's clients send it). |

Other keys are ignored.

**The order a request is written in counts**, as it does for jev. A choice's options are asked in the order the
request wrote them, and every one of its prompts lists them in that order; a `state` that is a JSON object is shown to
the model with its keys in the order written. The same options in another order are another prompt, and the answers
differ. Between two equally probable options the first as written is the choice. A caller that builds its request
from a map that sorts or shuffles keys writes them in that order. A key written twice keeps its first place and its
last value. An option's description or a level that is not a string is asked as JSON on one line with sorted keys.

Where Norn's reading differs from jev's: `type` may be absent (jev requires it), `model` is not required, an empty
`state` is accepted, and the limits are the ones below, not jev's.

- **Who uses it:** every caller of the socket; `norn ask` and `norn bench`.
- **Where:** `src/lib.rs` (`answer`, `plan`, `render_state`), `src/ordered.rs` (the reader that keeps the order).

## An answer

The answer to the request above (the numbers are an illustration, not a measurement):

```json
{"model": "jevos-v4",
 "answers": {
   "misfire": {"type": "noul", "noul": 0.97},
   "system":  {"type": "choice", "choice": "ignition",
               "probabilities": {"brakes": 0.04, "fuel": 0.06, "ignition": 0.9}, "confidence": 0.85},
   "urgency": {"type": "score", "score": 1.6, "legend": {"0": "low", "1": "medium", "2": "high", "3": "critical"},
               "probabilities": {"0": 0.1, "1": 0.3, "2": 0.5, "3": 0.1}, "confidence": 0.4}},
 "usage": {"input_tokens": 16, "output_tokens": 0}}
```

On the socket this is one line. Its keys come in no promised order: a caller reads them by name.

| Key | What |
| --- | --- |
| `model` | `"jevos-v4"`. |
| `answers.NAME.type` | The question's type. |
| `answers.NAME.noul` | A yes/no: P(yes), 0 to 1. |
| `answers.NAME.choice` | A choice: the key of the most probable option. |
| `answers.NAME.probabilities` | A choice: an object, each option's key with its probability (they sum to 1). A score: an object, each level's number (`"0"` for the lowest) with its probability (they sum to 1). |
| `answers.NAME.legend` | A score: an object, each level's number with the level as the request gave it. |
| `answers.NAME.score` | A score: the expected level, counted from 0 for the lowest (1.6 is between the second and third level). |
| `answers.NAME.confidence` | A choice or a score: 0 (no better than even) to 1 (certain). |
| `usage.input_tokens` | The text's length in the model's tokens (jev counts the questions' tokens too). |
| `usage.output_tokens` | Always 0. |

These are jev's answer shapes, key for key; only `usage.input_tokens` counts differently, and `model` names the model
Norn runs. A choice is asked as one yes/no question per option, a score as one per level above the lowest; how their
answers become the distribution and the confidence is jev's (`choose` and `rate` in `src/lib.rs`).

- **Who uses it:** every caller of the socket.
- **Where:** `src/lib.rs` (`answer`, `choose`, `rate`).

## Limits

| What | Limit |
| --- | --- |
| A request line | 262,144 bytes |
| Questions in a request | 64 |
| Options of a choice, levels of a score | 2 to 16 |
| Yes/no questions a request becomes (1 per yes/no, 1 per option, 1 per level above the lowest) | 128 |
| A question as the model reads it (its instructions with its options or levels) | 4,096 bytes |
| A question's name | 128 bytes |
| The text as the model reads it (a JSON `state` written out) | 65,536 bytes |
| The text | It must fit the model's 8,192 tokens with its longest question: the text's tokens, plus that question's bytes, plus 28, is at most 8,192 |

A request over a limit gets an error object (`too_large`) and is not shown to the model. After a line over the size
limit the connection is closed, because where that line ends is unknown.

- **Who uses it:** every caller of the socket (a caller with more questions than fit sends several requests).
- **Where:** the constants at the top of `src/lib.rs`.

## Errors

A request that is not answered gets one line with one key:

```json
{"error": {"code": "no_model", "message": "the model is not at /home/me/.local/share/norn/models/jevos-v4-q8_0.gguf: `norn fetch` prints where to get it (Norn downloads nothing)"}}
```

| `code` | When | The model server afterwards |
| --- | --- | --- |
| `bad_request` | The line is not JSON, or not a request (no `state`, no questions, an unknown type, a choice or score without at least two options or levels). | untouched |
| `too_large` | A limit above is passed, or the model server finds the text too long for its context. | stays |
| `no_model` | The model file is not there. The message names the path. Norn never downloads it. | not started |
| `engine` | `llama-server` is not installed, did not start, ended, or answered something Norn cannot read; or Norn's environment is wrong (no `XDG_RUNTIME_DIR`, a bad `NORN_THREADS`). | stopped; the next request starts a new one |
| `engine` | `llama-server` refused the request with an HTTP error of its own (the message carries its status and reason). | stays |
| `timeout` | The model did not load within 120 seconds, or did not answer a request within 60. | stopped; the next request starts a new one |

`message` is a sentence for a person or a log; callers act on `code` only, and treat every error as "no answer".

- **Who uses it:** every caller of the socket.
- **Where:** `src/engine.rs` (`Code`, `Error`), `src/llama_server.rs`.

## Starting, idling and stopping

- Nothing of Norn runs until a request arrives. The first request starts the model server and waits for the model to
  load; a caller with a short time limit gets no answer for that one and an answer for the next.
- After 60 seconds without a request (`norn serve --idle SECONDS`) the model server is stopped. Started by its socket
  unit, Norn then ends too, and systemd starts it again for the next connection; started by hand it stays and listens.
- The model server is a child of Norn: it ends when Norn ends, however Norn ends.

- **Who uses it:** every caller (the wait on a first request); Labyrinth OS (the package installs the two units).
- **Where:** `src/serve.rs` (`run`), `src/llama_server.rs`.

## The model, the programs and the environment

- **What:**
  - The model is `$NORN_MODEL`, else `~/.local/share/norn/models/jevos-v4-q8_0.gguf` (942,872,288 bytes, SHA-256
    `7fbb74c20533447d9d01a6642315badf112229551eb48192ff7047e64e5cc76c`, from `https://huggingface.co/feder-cr/jev`).
    Whoever installs Norn puts it there; `norn fetch` prints the address, the checksum, and the commands that fetch
    the file and check it.
  - The model server is `/usr/bin/llama-server` of the package `llama-cpp` (`NORN_LLAMA_SERVER` names another). Norn
    starts it on the CPU only, offline, on a Unix socket in `$XDG_RUNTIME_DIR/norn/engine.PID.N/` (mode 0700), and
    passes it no `LLAMA_*` or `HF_*` variable.
  - `NORN_THREADS` sets the CPU threads for the model (llama-server's own choice when unset).
  - The program is `/usr/bin/norn`: `serve`, `ask` (a request on standard input or `--file`, the answer line on standard
    output; ends with 1 for an error object), `bench`, `fetch`, `version`.
  - The user units are `norn.socket` and `norn.service`.
- **Who uses it:** Labyrinth OS (the package's files and run-time dependency, the model's place for its installer);
  scripts (`norn ask`).
- **Where:** `src/paths.rs`, `src/llama_server.rs` (`Config`, `arguments`), `src/main.rs`, `packaging/`.

## What Norn uses from others

- **llama.cpp's server** (not an Artifex project): its flags (`--model`, `--host` with a path ending in `.sock`,
  `--ctx-size`, `--parallel`, `--device none`, `--gpu-layers`, `--no-kv-offload`, `--no-op-offload`, `--offline`,
  `--no-webui`, `--cache-ram`, `--log-verbosity`, `--threads`) and its HTTP API (`GET /health`, `POST /tokenize`,
  `POST /completion` with `grammar`, `n_probs` and `post_sampling_probs`). `cargo test --lib -- --ignored` checks the
  flags against the installed package.
- **jev's wire format and its model jevos** (MIT; see NOTICE).
