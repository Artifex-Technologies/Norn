//! `norn`: the service and its small tools.
//! - `norn serve`: the service on its Unix socket (docs/CONTRACTS.md);
//! - `norn ask`: one request answered, through the service or with a model server of its own (`--direct`);
//! - `norn bench`: the latency case, or a file of requests compared with recorded answers;
//! - `norn fetch`: where the model is, its checksum, and the commands that fetch and check it. Norn itself downloads
//!   nothing.
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use norn::llama_server::LlamaServer;
use norn::serve::{Options, Socket};
use norn::{bench, client, paths, Json};
use serde_json::Value;

const USAGE: &str = "usage:
  norn serve [--socket PATH] [--idle SECONDS]
      the service: one JSON request per line, one JSON answer per line, on $XDG_RUNTIME_DIR/norn/norn.sock;
      the model server starts with the first request and stops after SECONDS without one (60)
  norn ask [--file FILE] [--socket PATH | --direct]
      answers the request on standard input (or in FILE) through the service; --direct runs the model itself
  norn bench [--runs N] [--requests FILE [--answers FILE]] [--socket PATH | --direct]
      the latency case, N timed runs (20) after 3 warm-ups; or each request of FILE (one per line) timed once and
      compared with the recorded answer on the same line of the answers file
  norn fetch
      prints where the model is published, its checksum, where it goes, and the commands that fetch and check it
  norn version

environment: NORN_MODEL (the GGUF; else ~/.local/share/norn/models/jevos-v4-q8_0.gguf), NORN_LLAMA_SERVER
(else /usr/bin/llama-server), NORN_THREADS (CPU threads for the model)";

/// How long `ask` and `bench` wait for the service: the first request may wait for the model to load.
const PATIENCE: Duration = Duration::from_secs(180);
/// Two answers within this of each other count as the same.
const SAME: f64 = 0.02;

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let command = if args.is_empty() { String::new() } else { args.remove(0) };
    let done = match command.as_str() {
        "serve" => serve(Args(args)),
        "ask" => ask(Args(args)),
        "bench" => run_bench(Args(args)),
        "fetch" => Args(args).end().map(|()| fetch()),
        "version" | "--version" => Args(args).end().map(|()| {
            println!("norn {}", env!("CARGO_PKG_VERSION"));
            true
        }),
        "help" | "--help" | "-h" => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        _ => Err(Failed::Usage(if command.is_empty() { "no command".to_string() } else { format!("no command {command}") })),
    };
    match done {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(Failed::Run(message)) => {
            eprintln!("norn: {message}");
            ExitCode::FAILURE
        }
        Err(Failed::Usage(message)) => {
            eprintln!("norn: {message}\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

/// Why a command did not run: it was called wrongly, or something it needs failed.
enum Failed {
    Usage(String),
    Run(String),
}

/// What is left of the command line.
struct Args(Vec<String>);

impl Args {
    /// Takes a flag without a value; whether it was there.
    fn flag(&mut self, name: &str) -> bool {
        let at = self.0.iter().position(|a| a == name);
        at.map(|at| self.0.remove(at)).is_some()
    }

    /// Takes a flag and its value.
    fn value(&mut self, name: &str) -> Result<Option<String>, Failed> {
        let Some(at) = self.0.iter().position(|a| a == name) else { return Ok(None) };
        if at + 1 >= self.0.len() {
            return Err(Failed::Usage(format!("{name} needs a value")));
        }
        self.0.remove(at);
        Ok(Some(self.0.remove(at)))
    }

    /// A flag's value as a whole number of at least `least`.
    fn number(&mut self, name: &str, least: u64) -> Result<Option<u64>, Failed> {
        match self.value(name)? {
            None => Ok(None),
            Some(text) => match text.parse::<u64>() {
                Ok(n) if n >= least && n <= 1_000_000 => Ok(Some(n)),
                _ => Err(Failed::Usage(format!("{name} needs a whole number, {least} or more"))),
            },
        }
    }

    /// Nothing may be left.
    fn end(self) -> Result<(), Failed> {
        match self.0.first() {
            None => Ok(()),
            Some(extra) => Err(Failed::Usage(format!("{extra}: not understood here"))),
        }
    }
}

fn serve(mut args: Args) -> Result<bool, Failed> {
    // first of all: the socket systemd may have passed must be taken before any other file is opened
    let inherited = Socket::inherited().map_err(Failed::Run)?;
    let idle = Duration::from_secs(args.number("--idle", 1)?.unwrap_or(60));
    let named = args.value("--socket")?.map(PathBuf::from);
    args.end()?;
    let options = Options { idle, exit_when_idle: inherited.is_some(), ..Options::default() };
    let socket = match inherited {
        Some(socket) => {
            eprintln!("norn: started by systemd for its socket; ends after {} s without a request", idle.as_secs());
            socket
        }
        None => {
            let path = named.map(Ok).unwrap_or_else(paths::socket).map_err(Failed::Run)?;
            let socket = Socket::bind(&path).map_err(Failed::Run)?;
            eprintln!("norn: listening on {}; the model server stops after {} s without a request", path.display(), idle.as_secs());
            socket
        }
    };
    let mut engine = LlamaServer::from_env();
    norn::serve::run(&socket, &mut engine, &options).map_err(|e| Failed::Run(format!("the socket: {e}")))?;
    Ok(true)
}

/// Where a request is answered: by the service, or by a model server this process starts.
enum Target {
    Service(PathBuf),
    Direct(Box<LlamaServer>),
}

impl Target {
    /// From `--direct` or `--socket PATH`; the service's own socket when neither is given.
    fn from(args: &mut Args) -> Result<Target, Failed> {
        let named = args.value("--socket")?.map(PathBuf::from);
        match (args.flag("--direct"), named) {
            (true, Some(_)) => Err(Failed::Usage("--direct and --socket do not go together".to_string())),
            (true, None) => Ok(Target::Direct(Box::new(LlamaServer::from_env()))),
            (false, Some(path)) => Ok(Target::Service(path)),
            (false, None) => Ok(Target::Service(paths::socket().map_err(Failed::Run)?)),
        }
    }

    /// The answer line's object: an answer, or an error object.
    fn send(&mut self, request: &Json) -> Result<Value, Failed> {
        match self {
            Target::Service(socket) => client::ask(socket, request, PATIENCE).map_err(Failed::Run),
            Target::Direct(engine) => Ok(norn::answer(engine.as_mut(), request).unwrap_or_else(|e| e.to_json())),
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Target::Service(_) => "through the service",
            Target::Direct(_) => "with a model server of its own",
        }
    }
}

fn ask(mut args: Args) -> Result<bool, Failed> {
    let file = args.value("--file")?;
    let mut target = Target::from(&mut args)?;
    args.end()?;
    let text = match &file {
        Some(file) => std::fs::read_to_string(file).map_err(|e| Failed::Run(format!("{file}: {e}")))?,
        None => std::io::read_to_string(std::io::stdin().lock()).map_err(|e| Failed::Run(format!("standard input: {e}")))?,
    };
    let request = Json::parse(text.as_bytes()).ok_or_else(|| Failed::Run("the request is not JSON".to_string()))?;
    let answer = target.send(&request)?;
    println!("{answer}");
    Ok(answer.get("error").is_none())
}

/// One request timed; an error object is a failure here.
fn timed(target: &mut Target, request: &Json) -> Result<(Value, f64), Failed> {
    let started = Instant::now();
    let answer = target.send(request)?;
    let ms = started.elapsed().as_secs_f64() * 1000.0;
    match answer.get("error") {
        Some(error) => Err(Failed::Run(format!("no answer: {error}"))),
        None => Ok((answer, ms)),
    }
}

fn run_bench(mut args: Args) -> Result<bool, Failed> {
    let runs = args.number("--runs", 1)?.unwrap_or(20) as usize;
    let requests = args.value("--requests")?;
    let answers = args.value("--answers")?;
    let mut target = Target::from(&mut args)?;
    args.end()?;
    if answers.is_some() && requests.is_none() {
        return Err(Failed::Usage("--answers goes with --requests".to_string()));
    }
    let case = bench::latency_case();
    let (_, first) = timed(&mut target, &case)?;
    println!("first answer after {first:.0} ms ({}; the model loads when its server is not running)", target.name());
    let Some(requests) = requests else {
        for _ in 0..2 {
            timed(&mut target, &case)?;
        }
        let mut times = vec![];
        let mut last = Value::Null;
        for _ in 0..runs {
            let (answer, ms) = timed(&mut target, &case)?;
            times.push(ms);
            last = answer;
        }
        println!(
            "text {} tokens, 3 questions (7 yes/no prompts): median {:.1} ms, fastest {:.1}, slowest {:.1} ({runs} runs after 3 warm-ups)",
            last["usage"]["input_tokens"],
            bench::at_share(&times, 0.5),
            bench::at_share(&times, 0.0),
            bench::at_share(&times, 1.0),
        );
        println!("{last}");
        return Ok(true);
    };

    // a file's lines, each read as JSON: requests in the order they were written, answers as they are
    fn lines<T>(file: &str, read: impl Fn(&str) -> Option<T>) -> Result<Vec<T>, Failed> {
        let text = std::fs::read_to_string(file).map_err(|e| Failed::Run(format!("{file}: {e}")))?;
        let parsed: Option<Vec<T>> = text.lines().filter(|l| !l.trim().is_empty()).map(read).collect();
        parsed.ok_or_else(|| Failed::Run(format!("{file}: not one JSON object per line")))
    }
    let requests = lines(&requests, |line| Json::parse(line.as_bytes()))?;
    let recorded = answers.as_deref().map(|file| lines(file, |line| serde_json::from_str::<Value>(line).ok())).transpose()?;
    if recorded.as_ref().is_some_and(|recorded| recorded.len() != requests.len()) {
        return Err(Failed::Run("the answers file does not have one line per request".to_string()));
    }
    let (mut times, mut differences, mut unlike) = (vec![], vec![], 0usize);
    for (i, request) in requests.iter().enumerate() {
        let (answer, ms) = timed(&mut target, request)?;
        times.push(ms);
        match recorded.as_ref().map(|recorded| bench::largest_difference(&answer, &recorded[i])) {
            None => println!("{}: {ms:.1} ms", i + 1),
            Some(Some(difference)) => {
                differences.push(difference);
                println!("{}: {ms:.1} ms, largest difference {difference:.4}", i + 1);
            }
            Some(None) => {
                unlike += 1;
                println!("{}: {ms:.1} ms, the recorded answer has another shape", i + 1);
            }
        }
    }
    println!("{} requests, each timed once: median {:.1} ms", times.len(), bench::at_share(&times, 0.5));
    if recorded.is_some() {
        println!(
            "largest difference per request: median {:.3}, 90th percentile {:.3}, largest {:.3}; {} of {} within {SAME}",
            bench::at_share(&differences, 0.5),
            bench::at_share(&differences, 0.9),
            bench::at_share(&differences, 1.0),
            differences.iter().filter(|d| **d <= SAME).count(),
            requests.len(),
        );
    }
    Ok(unlike == 0)
}

/// A path or address as one word for a shell.
fn quoted(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

fn fetch() -> bool {
    println!("model:    {} ({} bytes; MIT, by Federico Elia and Loris Salsi)", paths::MODEL_FILE, paths::MODEL_BYTES);
    println!("address:  {}", paths::MODEL_URL);
    println!("sha256:   {} (the publisher's list: {})", paths::MODEL_SHA256, paths::MODEL_CHECKSUMS);
    let place = match paths::model() {
        Ok(place) => place,
        Err(why) => {
            println!("goes to:  unknown ({why})");
            return false;
        }
    };
    let there = match std::fs::metadata(&place) {
        Ok(meta) if meta.is_file() && meta.len() == paths::MODEL_BYTES => "there, with the published size".to_string(),
        Ok(meta) if meta.is_file() => format!("there, but {} bytes", meta.len()),
        _ => "not there".to_string(),
    };
    println!("goes to:  {} ({there})", place.display());
    println!("\nNorn downloads nothing itself. To fetch the model and check it:");
    let folder = place.parent().unwrap_or(Path::new("."));
    println!(
        "  mkdir -p {} && curl --fail --location --continue-at - --output {} {}",
        quoted(&folder.to_string_lossy()),
        quoted(&place.to_string_lossy()),
        quoted(paths::MODEL_URL)
    );
    println!("  echo {} | sha256sum --check", quoted(&format!("{}  {}", paths::MODEL_SHA256, place.display())));
    true
}
