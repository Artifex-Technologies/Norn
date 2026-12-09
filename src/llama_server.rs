//! The model behind Norn: llama.cpp's `llama-server` (the package llama-cpp), started when a request needs it, as a child
//! of Norn, with the jevos GGUF, on a Unix socket in a folder only this account can enter. One request's prompts go to it
//! in one call; each answer is limited to "0" or "1" by a grammar, and P(yes) is read from the probabilities it returns
//! for those two tokens. The prompts of a request share their start, and the server runs one prompt at a time and keeps
//! what it read, so the text is read once.
//!
//! What it must never do: use the graphics card (every flag that keeps layers and work off it is passed, and CUDA is
//! shown no device), fetch anything (`--offline`, and no `LLAMA_*` or `HF_*` variable reaches it), listen anywhere but
//! on its private socket, or outlive Norn (the kernel ends it when the thread that started it ends: start it from a
//! thread that lives as long as the engine does).
use std::ffi::OsString;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::http::{self, Failure};
use crate::{paths, Code, Engine, Error, CONTEXT_TOKENS};

/// The grammar that limits an answer to one of jev's two answer tokens.
const GRAMMAR: &str = "root ::= \"0\" | \"1\"";
/// How many candidates the server keeps and returns for the answer token: "0" and "1" are among the first of them.
const CANDIDATES: u32 = 40;
/// The longest answer read from the server (it repeats each prompt in its answer).
const MAX_ANSWER: usize = 32 * 1024 * 1024;

/// What the engine runs and how long it waits.
#[derive(Debug, Clone)]
pub struct Config {
    /// llama.cpp's server program.
    pub program: PathBuf,
    /// The jevos GGUF.
    pub model: PathBuf,
    /// Norn's folder under the runtime folder; the server's socket gets a folder of its own inside.
    pub runtime_dir: PathBuf,
    /// CPU threads for the model; the server's own choice when none.
    pub threads: Option<u32>,
    /// How long the model may take to load.
    pub start_timeout: Duration,
    /// How long one call (all the prompts of a request) may take.
    pub call_timeout: Duration,
}

impl Config {
    /// The configuration from the environment: `NORN_LLAMA_SERVER` (else `/usr/bin/llama-server`), `NORN_MODEL` (else
    /// the model's place in the home folder), `NORN_THREADS`, and Norn's folder under `XDG_RUNTIME_DIR`.
    pub fn from_env() -> Result<Config, Error> {
        let trouble = |message: String| Error::new(Code::Engine, message);
        let threads = match std::env::var("NORN_THREADS") {
            Ok(text) => match text.parse::<u32>() {
                Ok(n) if (1..=1024).contains(&n) => Some(n),
                _ => return Err(trouble("NORN_THREADS is not a number of threads".to_string())),
            },
            Err(_) => None,
        };
        Ok(Config {
            program: std::env::var_os("NORN_LLAMA_SERVER").filter(|p| !p.is_empty()).unwrap_or("/usr/bin/llama-server".into()).into(),
            model: paths::model().map_err(|m| Error::new(Code::NoModel, m))?,
            runtime_dir: paths::runtime_dir().map_err(trouble)?,
            threads,
            start_timeout: Duration::from_secs(120),
            call_timeout: Duration::from_secs(60),
        })
    }
}

/// The engine: not running until a request needs it, and stopped by [`Engine::rest`] or when dropped.
pub struct LlamaServer {
    /// The configuration, or why there is none: then every request is answered with that error.
    config: Result<Config, Error>,
    running: Option<Running>,
}

/// A started server: the process, its private folder, and its socket inside.
struct Running {
    child: Child,
    folder: PathBuf,
    socket: PathBuf,
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

/// Numbers the servers one process starts, so two engines never share a folder.
static STARTED: AtomicUsize = AtomicUsize::new(0);

impl LlamaServer {
    pub fn new(config: Config) -> LlamaServer {
        LlamaServer { config: Ok(config), running: None }
    }

    /// The engine as the environment configures it ([`Config::from_env`]). A wrong environment is not an error here:
    /// each request is answered with it, so a caller of the service reads why nothing is answered.
    pub fn from_env() -> LlamaServer {
        LlamaServer { config: Config::from_env(), running: None }
    }

    /// The flags the server is started with.
    fn arguments(config: &Config, socket: &Path) -> Vec<OsString> {
        let mut args: Vec<OsString> = vec!["--model".into(), config.model.clone().into(), "--host".into(), socket.into()];
        let fixed = [
            // the model's whole context for one prompt at a time: the prompts of a request follow each other on one
            // slot, each going on from what the one before left of their common start
            ("--ctx-size", Some(CONTEXT_TOKENS.to_string())),
            ("--parallel", Some("1".to_string())),
            // on the CPU: no device, no layer, no cache and no work on a graphics card
            ("--device", Some("none".to_string())),
            ("--gpu-layers", Some("0".to_string())),
            ("--no-kv-offload", None),
            ("--no-op-offload", None),
            // nothing fetched, no page served, no prompts kept in memory beside the slot's, warnings and errors only
            ("--offline", None),
            ("--no-webui", None),
            ("--cache-ram", Some("0".to_string())),
            ("--log-verbosity", Some("2".to_string())),
        ];
        for (flag, value) in fixed {
            args.push(flag.into());
            args.extend(value.map(OsString::from));
        }
        if let Some(threads) = config.threads {
            args.extend(["--threads".into(), threads.to_string().into()]);
        }
        args
    }

    /// Starts the server and waits until the model is loaded.
    fn start(&mut self) -> Result<(), Error> {
        let config = self.config.clone()?;
        let trouble = |message: String| Error::new(Code::Engine, message);
        if !config.model.is_file() {
            return Err(Error::new(
                Code::NoModel,
                format!("the model is not at {}: `norn fetch` prints where to get it (Norn downloads nothing)", config.model.display()),
            ));
        }
        if !config.program.is_file() {
            return Err(trouble(format!(
                "llama-server is not at {}: install the package llama-cpp, or name the program with NORN_LLAMA_SERVER",
                config.program.display()
            )));
        }
        paths::private_dir(&config.runtime_dir).map_err(trouble)?;
        sweep(&config.runtime_dir);
        let name = format!("engine.{}.{}", std::process::id(), STARTED.fetch_add(1, Ordering::Relaxed));
        let folder = config.runtime_dir.join(name);
        let socket = folder.join("llama.sock");
        paths::fits_a_socket(&socket).map_err(trouble)?;
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::DirBuilder::new().mode(0o700).create(&folder).map_err(|e| trouble(format!("{}: {e}", folder.display())))?;

        let mut command = Command::new(&config.program);
        command.args(Self::arguments(&config, &socket)).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::inherit());
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy();
            if ["LLAMA_", "HF_", "MTMD_", "LISTEN_"].iter().any(|prefix| text.starts_with(prefix)) {
                command.env_remove(&name);
            }
        }
        command.env("CUDA_VISIBLE_DEVICES", "");
        // SAFETY: getpid has no arguments and cannot fail.
        let norn = unsafe { libc::getpid() };
        // SAFETY: between fork and exec only prctl and getppid run, both async-signal-safe; no memory is allocated and
        // no lock taken. The child is ended by the kernel when the thread that started it ends, so it cannot outlive
        // Norn; if Norn ended before the request reached the kernel, the child stops here.
        unsafe {
            command.pre_exec(move || {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::getppid() != norn {
                    return Err(std::io::Error::from_raw_os_error(libc::ESRCH));
                }
                Ok(())
            });
        }
        let child = match command.spawn() {
            Ok(child) => child,
            Err(e) => {
                let _ = std::fs::remove_dir_all(&folder);
                return Err(trouble(format!("{} did not start: {e}", config.program.display())));
            }
        };
        let mut running = Running { child, folder, socket };

        let deadline = Instant::now() + config.start_timeout;
        loop {
            if let Ok(Some(status)) = running.child.try_wait() {
                return Err(trouble(format!("llama-server ended while it started ({status})")));
            }
            let each = deadline.min(Instant::now() + Duration::from_secs(1));
            if matches!(http::call(&running.socket, "GET", "/health", None, each, 4096), Ok(r) if r.status == 200) {
                break;
            }
            if Instant::now() >= deadline {
                let waited = config.start_timeout.as_secs_f64();
                return Err(Error::new(Code::Timeout, format!("the model did not load in {waited} s; its server was stopped")));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        self.running = Some(running);
        Ok(())
    }

    /// One call to the server (started first when it is not running, or has ended since): its JSON answer.
    fn post(&mut self, target: &str, body: &Value) -> Result<Value, Error> {
        if let Some(running) = &mut self.running {
            if !matches!(running.child.try_wait(), Ok(None)) {
                self.running = None;
            }
        }
        if self.running.is_none() {
            self.start()?;
        }
        let Some(socket) = self.running.as_ref().map(|running| running.socket.clone()) else {
            return Err(Error::new(Code::Engine, "llama-server is not running"));
        };
        let patience = self.config.as_ref().map(|config| config.call_timeout).unwrap_or_default();
        let deadline = Instant::now() + patience;
        let failure = match http::call(&socket, "POST", target, Some(body.to_string().as_bytes()), deadline, MAX_ANSWER) {
            Ok(response) if response.status == 200 => match serde_json::from_slice(&response.body) {
                Ok(answer) => return Ok(answer),
                Err(_) => Error::new(Code::Engine, "llama-server's answer is not JSON; it was stopped"),
            },
            // the server works and refuses this request: it stays
            Ok(response) => return Err(refusal(response.status, &response.body)),
            Err(Failure::Timeout) => {
                Error::new(Code::Timeout, format!("the model did not answer in {} s; its server was stopped", patience.as_secs_f64()))
            }
            Err(Failure::Connect(e)) => self.broke(e.to_string()),
            Err(Failure::Broken(what)) => self.broke(what),
        };
        // a server that is slow, gone or unreadable is not kept: the next request starts a new one
        self.running = None;
        Err(failure)
    }

    /// The error for a connection that failed: the server's end when it has ended (it may take a moment to be seen),
    /// else what broke.
    fn broke(&mut self, what: String) -> Error {
        let mut ended = None;
        for _ in 0..10 {
            ended = self.running.as_mut().and_then(|running| running.child.try_wait().ok().flatten());
            if ended.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        match ended {
            Some(status) => Error::new(Code::Engine, format!("llama-server ended ({status})")),
            None => Error::new(Code::Engine, format!("llama-server: {what}; it was stopped")),
        }
    }

    /// Stops the server for an answer Norn cannot use.
    fn unreadable(&mut self, error: Error) -> Error {
        self.running = None;
        error
    }
}

impl Engine for LlamaServer {
    fn count(&mut self, text: &str) -> Result<usize, Error> {
        let answer = self.post("/tokenize", &json!({"content": text, "add_special": true, "parse_special": true}))?;
        match answer.get("tokens").and_then(Value::as_array) {
            Some(tokens) => Ok(tokens.len()),
            None => Err(self.unreadable(Error::new(Code::Engine, "llama-server's answer has no tokens; it was stopped"))),
        }
    }

    fn yes_probabilities(&mut self, prompts: &[String]) -> Result<Vec<f64>, Error> {
        let prompt = match prompts {
            [] => return Ok(vec![]),
            [one] => json!(one),
            many => json!(many),
        };
        let body = json!({
            "prompt": prompt,
            "n_predict": 1,
            "grammar": GRAMMAR,
            "cache_prompt": true,
            "stream": false,
            // the probabilities as the model gives them: nothing cut off or reshaped before they are read
            "n_probs": CANDIDATES,
            "post_sampling_probs": true,
            "top_k": CANDIDATES,
            "top_p": 1.0,
            "min_p": 0.0,
            "typical_p": 1.0,
            "temperature": 1.0,
            "repeat_penalty": 1.0,
        });
        let answer = self.post("/completion", &body)?;
        probabilities(&answer, prompts.len()).map_err(|e| if e.code == Code::Engine { self.unreadable(e) } else { e })
    }

    fn rest(&mut self) {
        self.running = None;
    }
}

/// Removes the private folders of Norn processes that are gone (ended without stopping their server's folder).
fn sweep(runtime_dir: &Path) {
    let Ok(entries) = std::fs::read_dir(runtime_dir) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(pid) = name.to_str().and_then(|n| n.strip_prefix("engine.")).and_then(|n| n.split('.').next()?.parse::<i32>().ok()) else {
            continue;
        };
        // SAFETY: signal 0 sends nothing; the call only says whether the process exists.
        let gone = pid > 0 && unsafe { libc::kill(pid, 0) } != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH);
        if gone {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

/// The error for a request the server refused with an HTTP status.
fn refusal(status: u16, body: &[u8]) -> Error {
    let said: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    if said["error"]["type"] == "exceed_context_size_error" {
        return Error::new(Code::TooLarge, format!("the text and its question do not fit the model's {CONTEXT_TOKENS} tokens"));
    }
    let message: String =
        said["error"]["message"].as_str().unwrap_or("no reason given").chars().filter(|c| !c.is_control()).take(200).collect();
    Error::new(Code::Engine, format!("llama-server refused the request (HTTP {status}): {message}"))
}

/// P(yes) for each of `n` prompts from the server's answer to one call: one result (an object) or a list of them, each
/// with the place of its prompt.
fn probabilities(answer: &Value, n: usize) -> Result<Vec<f64>, Error> {
    let unreadable = |what: &str| Error::new(Code::Engine, format!("llama-server's answer {what}; it was stopped"));
    let results: Vec<&Value> = match answer {
        Value::Array(list) => list.iter().collect(),
        one @ Value::Object(_) => vec![one],
        _ => return Err(unreadable("is not a completion")),
    };
    if results.len() != n {
        return Err(unreadable("does not have one result per prompt"));
    }
    let mut ps: Vec<Option<f64>> = vec![None; n];
    for (place, result) in results.iter().enumerate() {
        let index = match result.get("index") {
            Some(index) => {
                index.as_u64().map(|i| i as usize).filter(|i| *i < n).ok_or_else(|| unreadable("names a prompt that was not sent"))?
            }
            None => place,
        };
        if result.get("truncated").and_then(Value::as_bool) == Some(true) {
            return Err(Error::new(Code::TooLarge, format!("the text and its question do not fit the model's {CONTEXT_TOKENS} tokens")));
        }
        let p = yes_of(result).ok_or_else(|| unreadable("has no probabilities for \"0\" and \"1\""))?;
        if ps[index].replace(p).is_some() {
            return Err(unreadable("answers one prompt twice"));
        }
    }
    Ok(ps.into_iter().flatten().collect())
}

/// P(yes) from one result: the probability of the token "1" against "0" among the candidates for the answer token,
/// given as probabilities (`top_probs`) or as their logarithms (`top_logprobs`).
fn yes_of(result: &Value) -> Option<f64> {
    let first = result.get("completion_probabilities").or_else(|| result.get("probs"))?.as_array()?.first()?;
    let (candidates, key) = match (first.get("top_probs"), first.get("top_logprobs")) {
        (Some(list), _) => (list.as_array()?, "prob"),
        (None, Some(list)) => (list.as_array()?, "logprob"),
        (None, None) => return None,
    };
    let (mut yes, mut no) = (0.0f64, 0.0f64);
    for candidate in candidates {
        let p = candidate.get(key)?.as_f64()?;
        let p = if key == "logprob" { p.exp() } else { p };
        if !p.is_finite() || p < 0.0 {
            return None;
        }
        match candidate.get("token")?.as_str()? {
            "1" => yes += p,
            "0" => no += p,
            _ => {}
        }
    }
    (yes + no > 0.0).then(|| (yes / (yes + no)).clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result(index: usize, yes: f64, no: f64) -> Value {
        json!({"index": index, "content": "1", "truncated": false, "tokens_evaluated": 40, "completion_probabilities": [
            {"id": 9, "token": "1", "bytes": [49], "prob": yes, "top_probs": [
                {"id": 9, "token": "1", "bytes": [49], "prob": yes},
                {"id": 8, "token": "0", "bytes": [48], "prob": no},
                {"id": 7, "token": " 1", "bytes": [32, 49], "prob": 0.25}]}]})
    }

    #[test]
    fn the_probability_of_yes_is_read_against_no_whatever_else_is_listed() {
        // after the grammar: only the two tokens
        assert_eq!(yes_of(&result(0, 0.97, 0.03)), Some(0.97));
        // before it: the two among others, so they do not sum to one
        let p = yes_of(&result(0, 0.6, 0.15)).unwrap();
        assert!((p - 0.8).abs() < 1e-12);
        // only one of the two among the candidates
        let only = json!({"completion_probabilities": [{"top_probs": [{"token": "0", "prob": 0.9}, {"token": "x", "prob": 0.1}]}]});
        assert_eq!(yes_of(&only), Some(0.0));
        // logarithms, and the older name of the list
        let logs =
            json!({"probs": [{"top_logprobs": [{"token": "1", "logprob": (0.25f64).ln()}, {"token": "0", "logprob": (0.75f64).ln()}]}]});
        assert!((yes_of(&logs).unwrap() - 0.25).abs() < 1e-12);
    }

    #[test]
    fn a_result_without_usable_probabilities_is_no_answer() {
        for wrong in [
            json!({}),
            json!({"completion_probabilities": []}),
            json!({"completion_probabilities": "none"}),
            json!({"completion_probabilities": [{}]}),
            json!({"completion_probabilities": [{"top_probs": {}}]}),
            json!({"completion_probabilities": [{"top_probs": []}]}),
            json!({"completion_probabilities": [{"top_probs": [{"token": "yes", "prob": 1.0}]}]}),
            json!({"completion_probabilities": [{"top_probs": [{"token": "1"}]}]}),
            json!({"completion_probabilities": [{"top_probs": [{"prob": 0.5}]}]}),
            json!({"completion_probabilities": [{"top_probs": [{"token": "1", "prob": "high"}]}]}),
            json!({"completion_probabilities": [{"top_probs": [{"token": "1", "prob": -0.5}, {"token": "0", "prob": 0.5}]}]}),
            json!({"completion_probabilities": [{"top_probs": [{"token": "1", "prob": 0.0}, {"token": "0", "prob": 0.0}]}]}),
            json!({"completion_probabilities": [{"top_logprobs": [{"token": "1", "logprob": 800.0}]}]}),
        ] {
            assert_eq!(yes_of(&wrong), None, "{wrong}");
        }
    }

    #[test]
    fn the_results_of_one_call_are_put_in_the_order_of_their_prompts() {
        let answer = json!([result(2, 0.3, 0.7), result(0, 0.1, 0.9), result(1, 0.2, 0.8)]);
        let ps = probabilities(&answer, 3).expect("three");
        assert!(ps.iter().zip([0.1, 0.2, 0.3]).all(|(a, b)| (a - b).abs() < 1e-12), "{ps:?}");
        // one prompt comes back as one object; results without a place are taken in order
        assert_eq!(probabilities(&result(0, 1.0, 0.0), 1).unwrap(), [1.0]);
        let mut unplaced = [result(0, 0.9, 0.1), result(0, 0.4, 0.6)];
        unplaced.iter_mut().for_each(|r| drop(r.as_object_mut().unwrap().remove("index")));
        let ps = probabilities(&json!(unplaced), 2).unwrap();
        assert!((ps[0] - 0.9).abs() < 1e-12 && (ps[1] - 0.4).abs() < 1e-12);
    }

    #[test]
    fn results_that_do_not_match_the_prompts_are_refused() {
        let codes = |answer: Value, n: usize| probabilities(&answer, n).expect_err("refused").code;
        assert_eq!(codes(json!("ok"), 1), Code::Engine);
        assert_eq!(codes(json!([]), 1), Code::Engine);
        assert_eq!(codes(json!([result(0, 0.5, 0.5)]), 2), Code::Engine);
        assert_eq!(codes(json!([result(0, 0.5, 0.5), result(0, 0.5, 0.5)]), 2), Code::Engine);
        assert_eq!(codes(json!([result(0, 0.5, 0.5), result(2, 0.5, 0.5)]), 2), Code::Engine);
        assert_eq!(codes(json!([result(0, 0.5, 0.5), {"index": 1}]), 2), Code::Engine);
        assert_eq!(codes(json!([result(0, 0.5, 0.5), {"index": "1"}]), 2), Code::Engine);
        // a prompt the server cut to fit its context is too large, not an answer
        let mut cut = result(0, 0.5, 0.5);
        cut["truncated"] = json!(true);
        assert_eq!(codes(cut, 1), Code::TooLarge);
    }

    #[test]
    fn a_refusal_says_what_the_server_said_and_knows_a_context_that_is_too_small() {
        let e = refusal(400, br#"{"error":{"code":400,"message":"the request exceeds the available context size","type":"exceed_context_size_error","n_prompt_tokens":9000,"n_ctx":8192}}"#);
        assert_eq!(e.code, Code::TooLarge);
        let e = refusal(500, b"{\"error\":{\"code\":500,\"message\":\"bad\\n\\u0007 grammar\",\"type\":\"server_error\"}}");
        assert_eq!((e.code, e.message.as_str()), (Code::Engine, "llama-server refused the request (HTTP 500): bad grammar"));
        let e = refusal(404, b"<html>not found</html>");
        assert_eq!(e.message, "llama-server refused the request (HTTP 404): no reason given");
        let long = format!("{{\"error\":{{\"message\":\"{}\"}}}}", "m".repeat(5_000));
        assert_eq!(refusal(500, long.as_bytes()).message.len(), "llama-server refused the request (HTTP 500): ".len() + 200);
    }

    #[test]
    fn the_server_is_told_to_stay_on_the_cpu_on_its_own_socket_and_offline() {
        let config = Config {
            program: "/usr/bin/llama-server".into(),
            model: "/models/jevos.gguf".into(),
            runtime_dir: "/run/norn".into(),
            threads: Some(6),
            start_timeout: Duration::from_secs(1),
            call_timeout: Duration::from_secs(1),
        };
        let args = LlamaServer::arguments(&config, Path::new("/run/norn/engine.1.0/llama.sock"));
        let args: Vec<&str> = args.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(
            args.join(" "),
            "--model /models/jevos.gguf --host /run/norn/engine.1.0/llama.sock --ctx-size 8192 --parallel 1 --device none \
             --gpu-layers 0 --no-kv-offload --no-op-offload --offline --no-webui --cache-ram 0 --log-verbosity 2 --threads 6"
        );
    }

    /// Every flag Norn passes is one the installed llama-server knows. Run by hand where the package is installed
    /// (`cargo test -- --ignored`); it only reads the program's help.
    #[test]
    #[ignore = "needs the package llama-cpp"]
    fn the_installed_llama_server_knows_every_flag() {
        let help = Command::new("/usr/bin/llama-server").arg("--help").output().expect("llama-server --help");
        let help = String::from_utf8_lossy(&help.stdout).to_string() + &String::from_utf8_lossy(&help.stderr);
        let config = Config {
            program: "/usr/bin/llama-server".into(),
            model: "m".into(),
            runtime_dir: "r".into(),
            threads: Some(1),
            start_timeout: Duration::ZERO,
            call_timeout: Duration::ZERO,
        };
        for arg in LlamaServer::arguments(&config, Path::new("s.sock")) {
            let arg = arg.to_string_lossy().to_string();
            if arg.starts_with("--") {
                let known = help.lines().any(|line| line.trim_start().starts_with('-') && line.split([',', ' ']).any(|word| word == arg));
                assert!(known, "llama-server --help does not list {arg}");
            }
        }
        assert!(help.contains("none = don't") && help.contains("UNIX socket"), "the device and socket notes changed");
    }
}
