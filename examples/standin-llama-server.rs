//! A stand-in for llama.cpp's `llama-server`, for Norn's tests and for trying the service without a model: it takes the
//! flags Norn passes, listens on the Unix socket named by `--host`, and answers `/health`, `/tokenize` and `/completion`
//! in the real server's shapes, from a script instead of a model.
//!
//! The script is the file named by `--model`, a JSON object (every key optional):
//! - `"yes"`: `[["text", 0.9], ..]`: a prompt whose question contains the text gets that P(yes); 0.5 otherwise;
//! - `"tokens"`: the number of tokens `/tokenize` reports (else one per word, and one more);
//! - `"load_ms"`: how long `/health` says the model is loading; `"answer_ms"`: how long `/completion` takes;
//! - `"fault"`: one way to go wrong, see `Fault`.
//!
//! It writes what it sees, one JSON object per line, to the script's path with `.log` added: its start (process id,
//! flags, what of the environment matters) and each request.
use std::io::{Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use norn::{Engine, Scripted};
use serde_json::{json, Value};

/// The ways the stand-in can go wrong, by the script's `"fault"`.
#[derive(Clone, Copy, PartialEq)]
enum Fault {
    None,
    /// Ends with status 3 before it listens.
    ExitAtStart,
    /// Ends when a completion is asked for.
    DieOnCompletion,
    /// The same, but only the first time (a file beside the script remembers).
    DieOnce,
    /// A completion that is not JSON.
    NotJson,
    /// Results without token probabilities.
    NoProbabilities,
    /// One result fewer than prompts.
    OneResultShort,
    /// A probability that is not a number.
    BadProbability,
    /// Bytes that are not HTTP.
    GarbageHttp,
    /// A body shorter than its Content-Length, then the connection closed.
    HalfAnswer,
    /// HTTP 500 with the server's error object.
    Status500,
    /// HTTP 400: the prompt exceeds the context.
    Context,
    /// A result that says its prompt was cut to fit.
    Truncated,
    // not faults, but other shapes a real server may answer in
    /// The body sent in chunks.
    Chunked,
    /// Logarithms of probabilities (`top_logprobs`) under the older name `probs`.
    Logprobs,
    /// The results in reverse order, each with its place.
    Shuffled,
    /// Other candidates beside "0" and "1", so the two do not sum to one.
    Crowded,
}

fn fault(script: &Value) -> Fault {
    match script["fault"].as_str().unwrap_or("") {
        "exit_at_start" => Fault::ExitAtStart,
        "die_on_completion" => Fault::DieOnCompletion,
        "die_once" => Fault::DieOnce,
        "not_json" => Fault::NotJson,
        "no_probabilities" => Fault::NoProbabilities,
        "one_result_short" => Fault::OneResultShort,
        "bad_probability" => Fault::BadProbability,
        "garbage_http" => Fault::GarbageHttp,
        "half_answer" => Fault::HalfAnswer,
        "status_500" => Fault::Status500,
        "context" => Fault::Context,
        "truncated" => Fault::Truncated,
        "chunked" => Fault::Chunked,
        "logprobs" => Fault::Logprobs,
        "shuffled" => Fault::Shuffled,
        "crowded" => Fault::Crowded,
        _ => Fault::None,
    }
}

fn main() {
    // before anything is opened: what Norn left open for this program beyond the three standard streams
    let inherited: Vec<String> =
        (3..16).filter_map(|fd| std::fs::read_link(format!("/proc/self/fd/{fd}")).ok()).map(|p| p.display().to_string()).collect();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let after = |flag: &str| args.iter().position(|a| a == flag).and_then(|at| args.get(at + 1)).cloned();
    let (Some(model), Some(host)) = (after("--model"), after("--host")) else {
        eprintln!("standin-llama-server: --model SCRIPT and --host SOCKET are needed");
        std::process::exit(2);
    };
    let script: Value = std::fs::read_to_string(&model).ok().and_then(|text| serde_json::from_str(&text).ok()).unwrap_or(json!({}));
    let log = PathBuf::from(format!("{model}.log"));
    let note = |entry: Value| {
        if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(&log) {
            let _ = writeln!(file, "{entry}");
        }
    };
    let environment: Vec<String> = std::env::vars_os()
        .map(|(name, _)| name.to_string_lossy().to_string())
        .filter(|name| ["LLAMA_", "HF_", "MTMD_", "LISTEN_"].iter().any(|prefix| name.starts_with(prefix)))
        .collect();
    note(json!({"event": "start", "pid": std::process::id(), "args": args, "environment": environment,
                "cuda": std::env::var("CUDA_VISIBLE_DEVICES").ok(), "inherited": inherited}));
    let fault = fault(&script);
    if fault == Fault::ExitAtStart {
        std::process::exit(3);
    }
    let listener = UnixListener::bind(&host).unwrap_or_else(|e| {
        eprintln!("standin-llama-server: {host}: {e}");
        std::process::exit(1)
    });
    let started = Instant::now();
    let table = script["yes"].as_array().cloned().unwrap_or_default();
    for mut stream in listener.incoming().flatten() {
        let Some((method, target, body)) = request(&mut stream) else { continue };
        note(json!({"event": "request", "method": method, "target": target, "body": body}));
        let loading = started.elapsed() < Duration::from_millis(script["load_ms"].as_u64().unwrap_or(0));
        let (status, answer) = match (method.as_str(), target.as_str()) {
            ("GET", "/health") if loading => {
                (503, json!({"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}}))
            }
            ("GET", "/health") => (200, json!({"status": "ok"})),
            ("POST", "/tokenize") => {
                let words = body["content"].as_str().unwrap_or("").split_whitespace().count() + 1;
                let tokens = script["tokens"].as_u64().map(|n| n as usize).unwrap_or(words);
                (200, json!({"tokens": vec![1; tokens]}))
            }
            ("POST", "/completion") => {
                std::thread::sleep(Duration::from_millis(script["answer_ms"].as_u64().unwrap_or(0)));
                let died = PathBuf::from(format!("{model}.died"));
                if fault == Fault::DieOnCompletion || (fault == Fault::DieOnce && !died.exists()) {
                    let _ = std::fs::write(&died, b"");
                    std::process::exit(4);
                }
                match fault {
                    Fault::Status500 => {
                        (500, json!({"error": {"code": 500, "message": "the stand-in was told to fail", "type": "server_error"}}))
                    }
                    Fault::Context => (
                        400,
                        json!({"error": {"code": 400, "message": "the request exceeds the available context size", "type": "exceed_context_size_error"}}),
                    ),
                    _ => completion(&body, &table, fault),
                }
            }
            _ => (404, json!({"error": {"code": 404, "message": "File Not Found", "type": "not_found_error"}})),
        };
        let body = if fault == Fault::NotJson && target == "/completion" { "the model says yes".to_string() } else { answer.to_string() };
        let reason = if status == 200 { "OK" } else { "Error" };
        let head = format!("HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nConnection: close\r\n");
        let _ = match fault {
            Fault::GarbageHttp if target == "/completion" => stream.write_all(b"\x00\x01 this is not HTTP\r\n\r\n"),
            // bodies are cut by bytes: a text that is not ASCII may be cut inside a character, as a real server's chunks may
            Fault::HalfAnswer if target == "/completion" => {
                let half = &body.as_bytes()[..body.len() / 2];
                stream.write_all(&[format!("{head}Content-Length: {}\r\n\r\n", body.len()).as_bytes(), half].concat())
            }
            Fault::Chunked => {
                let (first, rest) = body.as_bytes().split_at(body.len() / 2);
                let sized = |part: &[u8]| [format!("{:x}\r\n", part.len()).as_bytes(), part, b"\r\n"].concat();
                let head = format!("{head}Transfer-Encoding: chunked\r\n\r\n");
                stream.write_all(&[head.as_bytes(), &sized(first), &sized(rest), b"0\r\n\r\n"].concat())
            }
            _ => stream.write_all(format!("{head}Content-Length: {}\r\n\r\n{body}", body.len()).as_bytes()),
        };
    }
}

/// One request read from a connection: its method, its target, and its body as JSON (null when it has none).
fn request(stream: &mut UnixStream) -> Option<(String, String, Value)> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let (mut head, mut byte) = (vec![], [0u8; 1]);
    while !head.ends_with(b"\r\n\r\n") {
        if stream.read(&mut byte).ok()? != 1 {
            return None;
        }
        head.push(byte[0]);
    }
    let head = String::from_utf8(head).ok()?;
    let mut first = head.lines().next()?.split(' ');
    let (method, target) = (first.next()?.to_string(), first.next()?.to_string());
    let length: usize =
        head.lines().find_map(|l| l.to_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse().ok())).flatten().unwrap_or(0);
    let mut body = vec![0u8; length];
    stream.read_exact(&mut body).ok()?;
    Some((method, target, serde_json::from_slice(&body).unwrap_or(Value::Null)))
}

/// The answer to a completion: one result for a single prompt, a list for several, as the real server answers. A
/// request Norn should never send (no grammar, more than one token, no probabilities) is refused.
fn completion(body: &Value, table: &[Value], fault: Fault) -> (u16, Value) {
    let asked_right = body["grammar"].as_str().is_some_and(|g| g.contains("\"0\"") && g.contains("\"1\""))
        && body["n_predict"] == 1
        && body["n_probs"].as_u64().unwrap_or(0) >= 2
        && body["stream"] == false;
    if !asked_right {
        return (400, json!({"error": {"code": 400, "message": "not a request Norn should send", "type": "invalid_request_error"}}));
    }
    let prompts: Vec<String> = match &body["prompt"] {
        Value::String(one) => vec![one.clone()],
        Value::Array(many) => many.iter().map(|p| p.as_str().unwrap_or("").to_string()).collect(),
        _ => vec![],
    };
    let mut engine =
        table.iter().fold(Scripted::new(), |engine, row| engine.yes(row[0].as_str().unwrap_or(""), row[1].as_f64().unwrap_or(0.5)));
    let ps = engine.yes_probabilities(&prompts).unwrap_or_default();
    let mut results: Vec<Value> = prompts
        .iter()
        .zip(&ps)
        .enumerate()
        .map(|(index, (prompt, p))| {
            let mut result = json!({
                "index": index, "content": if *p >= 0.5 { "1" } else { "0" }, "tokens": [], "id_slot": 0, "stop": true,
                "model": "standin", "tokens_predicted": 1, "tokens_evaluated": prompt.split_whitespace().count() + 1,
                "prompt": prompt, "has_new_line": false, "truncated": fault == Fault::Truncated, "stop_type": "limit",
                "stopping_word": "", "tokens_cached": 0,
            });
            let candidate = |token: &str, id: u32, p: f64| json!({"id": id, "token": token, "bytes": token.as_bytes(), "prob": p});
            match fault {
                Fault::NoProbabilities => {}
                Fault::BadProbability => result["completion_probabilities"] = json!([{"top_probs": [{"token": "1", "prob": "high"}]}]),
                Fault::Logprobs => {
                    let log =
                        |token: &str, p: f64| json!({"id": 1, "token": token, "bytes": token.as_bytes(), "logprob": p.max(1e-300).ln()});
                    result["probs"] = json!([{"id": 1, "token": "1", "logprob": 0.0, "top_logprobs": [log("1", *p), log("0", 1.0 - p)]}]);
                }
                Fault::Crowded => {
                    // half of the probability on other tokens: what a server gives that lists candidates before its grammar
                    let top =
                        [candidate("1", 1, p / 2.0), candidate(" 1", 3, 0.3), candidate("0", 0, (1.0 - p) / 2.0), candidate("yes", 4, 0.2)];
                    result["completion_probabilities"] = json!([{"id": 1, "token": "1", "prob": p / 2.0, "top_probs": top}]);
                }
                _ => {
                    let top = [candidate("1", 1, *p), candidate("0", 0, 1.0 - p)];
                    result["completion_probabilities"] = json!([{"id": 1, "token": "1", "bytes": [49], "prob": p, "top_probs": top}]);
                }
            }
            result
        })
        .collect();
    match fault {
        Fault::OneResultShort => drop(results.pop()),
        Fault::Shuffled => results.reverse(),
        _ => {}
    }
    if results.len() == 1 && fault != Fault::OneResultShort && matches!(body["prompt"], Value::String(_)) {
        return (200, results.remove(0));
    }
    (200, json!(results))
}
