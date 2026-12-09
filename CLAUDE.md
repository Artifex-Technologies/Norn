# CLAUDE.md: Norn

Guidance for Claude Code (and any AI agent) working in this repository. The standard layout every Artifex repository's
CLAUDE.md follows: what this is, build and test, rules, contracts, open work, know-how.

## 1. What this is

Norn answers quick questions about a text with probabilities (yes/no, a choice, a score), on the CPU, with jevos, a small
decision model, in jev's wire format. It is one small Rust program, `norn` (`src/`): a service on a Unix socket that
starts llama.cpp's `llama-server` on demand and stops it when idle, and the tools `ask`, `bench` and `fetch`. It is never
a chat assistant, and it never decides or allows anything: callers do, in code.

## 2. Build and test

Rust (stable). Every build and test under the memory cap and at nice 15:

```bash
CAP="systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 nice -n 15"
$CAP cargo build -j4 --release --locked          # target/release/norn
$CAP cargo test -j4 --locked                     # offline: no model, no llama-server
$CAP cargo clippy -j4 --locked --all-targets -- -D warnings
cargo fmt --all --check
$CAP cargo test -j4 --locked --lib -- --ignored  # only where llama-cpp is installed: reads `llama-server --help`
```

Run all the tests together (`cargo test`): the tests in `tests/` start `examples/standin-llama-server.rs`, which cargo
builds only then. Never set `RUST_MIN_STACK` around cargo. CI (`.github/workflows/rust.yml`) runs fmt, clippy, the tests
and `cargo audit`.

## 3. Rules

- **Privacy:** no host name, network address, account name or the owner's name in code, docs or commits. Docs are
  written in the first person as the owner ("I decided").
- **Work lands through pull requests**, one per finished item, on a branch named after its ID.
- **Tests never use the real model, the real `llama-server`, the graphics card, or anything of the account that runs
  them**: every test gets a made-up home and runtime folder, and the stand-in server. A test that starts `norn` empties
  its environment first (`tests/cli.rs`).
- **The model server stays on the CPU, offline and private**: keep every flag in `arguments` (`src/llama_server.rs`)
  that says so, the scrubbed environment, and the 0700 folder. Norn never downloads anything, the model included.
- **Norn gives probabilities, never permissions.** Nothing here may decide for a caller.
- **Nothing resident:** the model server stops when idle, and ends with Norn however Norn ends.
- **Few crates, pinned exactly** (`=x.y.z`): `serde_json`, `serde_core` (the crate serde_json is built on, named for
  the reader in `src/ordered.rs`; nothing more is compiled for it) and `libc` today. A new one needs a real reason. No
  HTTP crate: `src/http.rs` is the client.
- **Errors are values** (`Error` with a `Code`); what a client or the model server sends is never trusted to be well
  formed. Test what you add, with the failure and hostile-input cases.
- **Public docs** say what is built and how to use and test it; no plans, no to-do lists.

## 4. Contracts

- The socket, the request and answer shapes, the limits, the errors, the idle behaviour, the model's place and the
  program's commands: [docs/CONTRACTS.md](docs/CONTRACTS.md). A change to any of them updates that file in the same
  commit and is flagged `CONTRACT:` in the commit message.
- Norn uses llama.cpp's server (its flags and HTTP API) and jev's wire format; both are listed at the end of
  docs/CONTRACTS.md.

## 5. Open work

docs/plans/BACKLOG.md and docs/plans/LOG.md (private; ask the owner).

## 6. Know-how

- **Layout:** `src/lib.rs` (the wire format, the limits, the prompt layout, the maths from yes/no probabilities to a
  choice or a score: no engine), `src/ordered.rs` (`Json`, a request as it was written), `src/engine.rs` (the `Engine`
  trait, `Error`, the `Scripted` stand-in engine), `src/llama_server.rs` (the real engine: the child process and what
  it is asked), `src/http.rs` (the HTTP/1.1 client over a Unix socket), `src/serve.rs` (the socket service),
  `src/client.rs` and `src/bench.rs` (for `ask` and `bench`), `src/paths.rs` (the socket, the model, the folder
  checks), `src/main.rs` (the commands), `packaging/` (the user units).
- **Two stand-ins:** `Scripted` replaces the engine inside the process (unit tests); the stand-in server replaces
  `llama-server` as a program (its script is the file given as the model; it logs what it saw to `MODEL.log`). Add a
  way to go wrong to its `Fault` list when the engine learns to handle one.
- **The model server ends with the thread that started it** (the kernel's parent-death signal): start the engine from a
  thread that lives as long as the engine.
- **Probabilities:** P(yes) is the probability of the token "1" against "0" among the candidates `llama-server` returns
  for the answer token. The sampling settings in `yes_probabilities` keep those two numbers as the model gives them;
  change them only with a comparison against recorded answers (`norn bench --requests --answers`).
- **Order matters:** a choice's options are asked, and a JSON text is shown, in the order the request wrote them, as
  jev does; both are part of the prompt, so another order gives other answers. A request is therefore read into `Json`
  (`src/ordered.rs`), never into `serde_json::Value`, which sorts keys; `json!` sorts too, so a test about order writes
  its request as text. Answers are built as `Value`: their key order is promised to nobody.
- **The model is not in the repository and not needed for the tests.** With it: `norn ask --direct` and `norn bench`.
