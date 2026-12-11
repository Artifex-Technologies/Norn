//! The `norn` program itself, in a made-up home with the stand-in llama-server: the service by hand and started for
//! its socket, `ask`, `bench` and `fetch`. Every run gets an emptied environment, so nothing of the real account (its
//! runtime folder, its model, a running Norn) can be reached.
mod common;

use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::MetadataExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

use common::{running, sky, sky_script, standin, until, Home};
use serde_json::{json, Value};

/// `norn` with nothing in its environment but the made-up home.
fn norn(home: &Home) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_norn"));
    command
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", &home.root)
        .env("XDG_RUNTIME_DIR", home.runtime())
        .env("NORN_MODEL", home.model())
        .env("NORN_LLAMA_SERVER", standin())
        .stdin(Stdio::null());
    command
}

/// Runs a command to its end with `input` on its standard input.
fn run(command: &mut Command, input: &str) -> Output {
    let mut child = command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().expect("norn");
    // a program that ends before it has read its input (a wrong command line, a missing variable) closes the pipe
    // under the write: that is its answer, which the test then looks at, not a failure of the test
    let _ = child.stdin.take().unwrap().write_all(input.as_bytes());
    child.wait_with_output().expect("norn's end")
}

fn out(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).to_string()
}

fn err(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).to_string()
}

/// The one JSON line a command printed.
fn line(output: &Output) -> Value {
    serde_json::from_str(out(output).trim_end()).unwrap_or_else(|_| panic!("not one JSON line: {:?} / {:?}", out(output), err(output)))
}

/// A started program that is ended when the test is over, whatever happens.
struct Started(Child);

impl Drop for Started {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn a_wrong_command_line_prints_the_usage_and_ends_with_2() {
    let home = Home::new("usage", json!({}));
    for args in [
        &[][..],
        &["decide"],
        &["serve", "--idle"],
        &["serve", "--idle", "soon"],
        &["serve", "--idle", "0"],
        &["ask", "extra"],
        &["ask", "--direct", "--socket", "x"],
        &["bench", "--answers", "a"],
        &["bench", "--runs", "0"],
        &["fetch", "now"],
    ] {
        let output = run(norn(&home).args(args), "");
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(err(&output).contains("usage:\n  norn serve") && out(&output).is_empty(), "{args:?}: {}", err(&output));
    }
    let output = run(norn(&home).arg("version"), "");
    assert_eq!((output.status.code(), out(&output).as_str()), (Some(0), concat!("norn ", env!("CARGO_PKG_VERSION"), "\n")));
    let output = run(norn(&home).arg("--help"), "");
    assert!(output.status.success() && out(&output).starts_with("usage:\n  norn serve"));
    assert!(home.log().is_empty() && !home.norn_dir().exists(), "none of this starts or makes anything");
}

#[test]
fn fetch_prints_where_the_model_is_and_fetches_nothing() {
    let home = Home::new("fetch", json!({}));
    let output = run(norn(&home).arg("fetch").env_remove("NORN_MODEL"), "");
    let text = out(&output);
    let place = home.root.join(".local/share/norn/models/jevos-v4-q8_0.gguf");
    assert!(output.status.success());
    assert!(text.contains("address:  https://huggingface.co/feder-cr/jev/resolve/main/jevos-v4-q8_0.gguf\n"), "{text}");
    assert!(text.contains("model:    jevos-v4-q8_0.gguf (942872288 bytes;"), "{text}");
    assert!(text.contains(&format!("goes to:  {} (not there)\n", place.display())), "{text}");
    let sum = "7fbb74c20533447d9d01a6642315badf112229551eb48192ff7047e64e5cc76c";
    assert!(
        text.contains(&format!("sha256:   {sum} (the publisher's list: https://github.com/feder-cr/jev/releases/tag/jevos-v4)\n")),
        "{text}"
    );
    // the two commands: the fetch, and the check of what was fetched (the line sha256sum reads: sum, two spaces, path)
    let commands = format!(
        "  mkdir -p '{}' && curl --fail --location --continue-at - --output '{}' 'https://huggingface.co/feder-cr/jev/resolve/main/jevos-v4-q8_0.gguf'\n  \
         echo '{sum}  {}' | sha256sum --check\n",
        place.parent().unwrap().display(),
        place.display(),
        place.display()
    );
    assert!(text.ends_with(&commands), "{text}");
    assert!(!place.parent().unwrap().exists(), "fetch made the model's folder");

    // a file that is there with another size is said to be
    let text = out(&run(norn(&home).arg("fetch"), ""));
    assert!(text.contains(&format!("goes to:  {} (there, but 2 bytes)\n", home.model().display())), "{text}");
    // a path with a quote in it stays one word for the shell
    let text = out(&run(norn(&home).arg("fetch").env("NORN_MODEL", "/models/it's here/m.gguf"), ""));
    assert!(text.contains("mkdir -p '/models/it'\\''s here' && curl"), "{text}");
    assert!(text.ends_with("  /models/it'\\''s here/m.gguf' | sha256sum --check\n"), "{text}");
    assert!(home.log().is_empty());
}

#[test]
fn ask_direct_answers_with_a_server_of_its_own_and_leaves_nothing_running() {
    let home = Home::new("direct", sky_script());
    let mut command = norn(&home);
    // variables that would send llama-server to the graphics card or to the network do not reach it
    command.args(["ask", "--direct"]).envs([
        ("LLAMA_ARG_N_GPU_LAYERS", "99"),
        ("LLAMA_ARG_HF_REPO", "someone/model"),
        ("HF_TOKEN", "secret"),
    ]);
    command.envs([("CUDA_VISIBLE_DEVICES", "0"), ("NORN_THREADS", "3")]);
    let output = run(&mut command, &sky("Is the sky blue?").to_string());
    assert!(output.status.success(), "{}", err(&output));
    assert_eq!(line(&output)["answers"]["q"], json!({"type": "noul", "noul": 0.99}));
    let start = &home.starts()[0];
    assert_eq!((&start["environment"], &start["cuda"]), (&json!([]), &json!("")));
    let args: Vec<&str> = start["args"].as_array().unwrap().iter().map(|a| a.as_str().unwrap()).collect();
    assert!(args.windows(2).any(|w| w == ["--threads", "3"]) && args.windows(2).any(|w| w == ["--gpu-layers", "0"]));
    assert!(!running(home.pids()[0]) && home.engine_folders().is_empty());

    // a request written over several lines, from a file
    let file = home.root.join("request.json");
    let pretty = "{\n  \"state\": \"The sky is clear and blue today.\",\n  \"questions\": {\n    \"q\": {\"instructions\": \"Is it raining?\"}\n  }\n}\n";
    std::fs::write(&file, pretty).unwrap();
    let output = run(norn(&home).args(["ask", "--direct", "--file"]).arg(&file), "");
    assert_eq!(line(&output)["answers"]["q"]["noul"], 0.03);
}

#[test]
fn ask_ends_with_1_and_says_why_when_there_is_no_answer() {
    let home = Home::new("noanswer", json!({"tokens": 9_000}));
    // an error object is printed like an answer
    let output = run(norn(&home).args(["ask", "--direct"]), &sky("Is the sky blue?").to_string());
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(line(&output)["error"]["code"], "too_large");

    let output = run(norn(&home).args(["ask", "--direct"]).env("NORN_MODEL", home.root.join("none.gguf")), &sky("?").to_string());
    assert_eq!(output.status.code(), Some(1));
    let error = line(&output);
    assert_eq!(error["error"]["code"], "no_model");
    assert!(error["error"]["message"].as_str().unwrap().contains("`norn fetch` prints where to get it"));

    let output = run(norn(&home).args(["ask", "--direct"]).env("NORN_THREADS", "many"), &sky("?").to_string());
    assert_eq!(line(&output), json!({"error": {"code": "engine", "message": "NORN_THREADS is not a number of threads"}}));
    let output = run(norn(&home).args(["ask", "--direct"]).env_remove("XDG_RUNTIME_DIR"), &sky("?").to_string());
    assert_eq!(line(&output)["error"]["code"], "engine");

    // no service, and no request
    let output = run(norn(&home).arg("ask"), &sky("?").to_string());
    assert_eq!(output.status.code(), Some(1));
    assert!(
        out(&output).is_empty() && err(&output).contains("nothing answers on") && err(&output).contains("norn.socket"),
        "{}",
        err(&output)
    );
    let output = run(norn(&home).args(["ask", "--direct"]), "is the sky blue?");
    assert_eq!((output.status.code(), err(&output).as_str()), (Some(1), "norn: the request is not JSON\n"));
    let output = run(norn(&home).args(["ask", "--file", "/no/such/request.json"]), "");
    assert_eq!(output.status.code(), Some(1));
    let output = run(norn(&home).arg("ask").env_remove("XDG_RUNTIME_DIR"), &sky("?").to_string());
    assert!(output.status.code() == Some(1) && err(&output).contains("XDG_RUNTIME_DIR is not set"));
}

#[test]
fn the_service_answers_on_its_socket_and_stops_the_model_server_when_idle() {
    let home = Home::new("serve", sky_script());
    let socket = home.norn_dir().join("norn.sock");
    let mut service = Started(norn(&home).args(["serve", "--idle", "1"]).stderr(Stdio::null()).spawn().expect("norn serve"));
    assert!(until(Duration::from_secs(10), || socket.exists()), "no socket");
    let mode = |p: &std::path::Path| std::fs::symlink_metadata(p).unwrap().mode() & 0o777;
    assert_eq!((mode(&socket), mode(&home.norn_dir())), (0o600, 0o700));
    assert!(home.log().is_empty(), "the model server waits for the first request");

    let output = run(norn(&home).arg("ask"), &sky("Is the sky blue?").to_string());
    assert!(output.status.success(), "{}", err(&output));
    assert_eq!(line(&output)["answers"]["q"]["noul"], 0.99);
    let first = home.pids()[0];
    assert!(running(first));
    // a second service on the same socket is refused
    let output = run(norn(&home).arg("serve"), "");
    assert_eq!(output.status.code(), Some(1));
    assert!(
        err(&output).ends_with(&format!("norn.sock is taken: another norn serve holds {}\n", home.norn_dir().display())),
        "{}",
        err(&output)
    );

    // a second after the last request nothing of the model server is left; the service itself stays
    assert!(until(Duration::from_secs(5), || !running(first)), "the model server did not stop");
    assert!(home.engine_folders().is_empty());
    assert!(service.0.try_wait().unwrap().is_none(), "the service ended");
    let output = run(norn(&home).args(["ask", "--socket"]).arg(&socket), &sky("Is it raining?").to_string());
    assert_eq!(line(&output)["answers"]["q"]["noul"], 0.03);
    let second = home.pids()[1];
    assert!(running(second) && second != first);

    // ended the hard way, the service takes its model server with it; the next one clears what was left
    service.0.kill().unwrap();
    service.0.wait().unwrap();
    assert!(until(Duration::from_secs(5), || !running(second)), "the model server outlived the service");
    assert!(socket.exists() && home.engine_folders().len() == 1, "nothing could tidy up");
    let _again = Started(norn(&home).args(["serve", "--idle", "1"]).stderr(Stdio::null()).spawn().expect("norn serve"));
    let mut answered = false;
    assert!(until(Duration::from_secs(10), || {
        let output = run(norn(&home).arg("ask"), &sky("Is the sky blue?").to_string());
        answered = output.status.success();
        answered
    }));
    let folders = home.engine_folders();
    assert_eq!(folders.len(), 1);
    assert!(!folders[0].to_string_lossy().contains(&format!("engine.{}.", service.0.id())), "the dead service's folder is still there");
}

#[test]
fn a_second_service_is_refused_even_before_the_first_has_put_its_socket_in_place() {
    let home = Home::new("twice", sky_script());
    let socket = home.norn_dir().join("norn.sock");
    let _first = Started(norn(&home).arg("serve").stderr(Stdio::null()).spawn().expect("norn serve"));
    assert!(until(Duration::from_secs(10), || socket.exists()), "no socket");
    // as if the first were still between its look at the path and its socket's move into place (two started at once)
    std::fs::remove_file(&socket).unwrap();
    let mut second = Started(norn(&home).arg("serve").stdout(Stdio::null()).stderr(Stdio::piped()).spawn().expect("norn serve"));
    let mut ended = None;
    assert!(until(Duration::from_secs(5), || {
        ended = second.0.try_wait().unwrap();
        ended.is_some()
    }));
    assert_eq!(ended.and_then(|status| status.code()), Some(1));
    let mut said = String::new();
    second.0.stderr.take().unwrap().read_to_string(&mut said).unwrap();
    assert_eq!(said, format!("norn: {} is taken: another norn serve holds {}\n", socket.display(), home.norn_dir().display()));
    assert!(!socket.exists(), "the refused one put nothing in place");
}

#[test]
fn started_for_its_socket_the_service_ends_itself_when_idle() {
    let home = Home::new("activated", sky_script());
    std::fs::create_dir_all(home.norn_dir()).unwrap();
    let socket = home.norn_dir().join("norn.sock");
    // what systemd does for norn.socket: it listens, and passes the socket as descriptor 3 with LISTEN_PID and LISTEN_FDS
    let listener = UnixListener::bind(&socket).unwrap();
    let passed = listener.as_raw_fd();
    let mut command = Command::new("/bin/sh");
    command.args(["-c", "export LISTEN_PID=$$; exec \"$0\" \"$@\"", env!("CARGO_BIN_EXE_norn"), "serve", "--idle", "1"]);
    command.env_clear().env("PATH", "/usr/bin:/bin").env("HOME", &home.root).env("XDG_RUNTIME_DIR", home.runtime());
    command.env("NORN_MODEL", home.model()).env("NORN_LLAMA_SERVER", standin()).env("LISTEN_FDS", "1");
    command.stdin(Stdio::null()).stderr(Stdio::piped());
    // SAFETY: between fork and exec only dup2 or fcntl runs, both async-signal-safe; the descriptor is this test's listener.
    unsafe {
        command.pre_exec(move || {
            let done = if passed == 3 { libc::fcntl(3, libc::F_SETFD, 0) } else { libc::dup2(passed, 3) };
            if done < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut service = Started(command.spawn().expect("norn serve"));

    let asked = Instant::now();
    let output = run(norn(&home).arg("ask"), &sky("Is the sky blue?").to_string());
    assert!(output.status.success(), "{}", err(&output));
    assert_eq!(line(&output)["answers"]["q"]["noul"], 0.99);
    let server = home.pids()[0];

    // a second after the request the service has ended by itself, with success, and the model server with it
    let mut ended = None;
    assert!(until(Duration::from_secs(8), || {
        ended = service.0.try_wait().unwrap();
        ended.is_some()
    }));
    assert!(ended.unwrap().success());
    assert!(asked.elapsed() >= Duration::from_secs(1), "ended before the idle time: {:?}", asked.elapsed());
    assert!(!running(server) && home.engine_folders().is_empty());
    let mut said = String::new();
    std::io::Read::read_to_string(service.0.stderr.as_mut().unwrap(), &mut said).unwrap();
    assert_eq!(said, "norn: started by systemd for its socket; ends after 1 s without a request\n");

    // the socket is systemd's: still there, still listening for the next start; and the model server never held it
    assert!(socket.exists());
    assert!(UnixStream::connect(&socket).is_ok());
    let inode = listener.as_fd_metadata().ino();
    let inherited = home.starts()[0]["inherited"].as_array().unwrap().clone();
    assert!(!inherited.contains(&json!(format!("socket:[{inode}]"))), "the model server inherited the service's socket: {inherited:?}");
}

#[test]
fn a_request_keeps_the_order_it_was_written_in_from_ask_to_the_model_server() {
    let home = Home::new("order", json!({"yes": [["Candidate: zebra", 0.2], ["Candidate: apple", 0.7], ["Candidate: Mango", 0.1]]}));
    let socket = home.norn_dir().join("norn.sock");
    let _service = Started(norn(&home).args(["serve", "--idle", "5"]).stderr(Stdio::null()).spawn().expect("norn serve"));
    assert!(until(Duration::from_secs(10), || socket.exists()), "no socket");
    // over several lines, with neither the questions, the options nor the text's keys in the order of their names
    let request = "{\"state\": {\"when\": \"now\", \"alert\": 7},\n \"questions\": {\n  \"which\": {\"type\": \"choice\", \
                   \"criteria\": {\"zebra\": \"striped\", \"apple\": null, \"Mango\": \"\"}},\n  \"sure\": {}}}\n";
    for direct in [false, true] {
        let mut command = norn(&home);
        command.arg("ask").args(direct.then_some("--direct"));
        let output = run(&mut command, request);
        assert!(output.status.success(), "{}", err(&output));
        let answer = line(&output);
        assert_eq!(answer["answers"]["which"]["choice"], "apple");
        assert!((answer["answers"]["which"]["probabilities"]["zebra"].as_f64().unwrap() - 0.2).abs() < 1e-9);
    }
    // what the model server was asked, through the service and directly: the same prompts, in the order written
    let calls = home.bodies("/completion");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["prompt"], calls[1]["prompt"]);
    let prompts: Vec<&str> = calls[0]["prompt"].as_array().unwrap().iter().map(|p| p.as_str().unwrap()).collect();
    assert_eq!(prompts.len(), 4);
    let text = "<evidence>\n{\n \"when\": \"now\",\n \"alert\": 7\n}\n</evidence>";
    assert_eq!(
        prompts[0],
        format!(
            "{text}\n\nQuestion: Which option fits the evidence best?\nCandidates:\n- zebra: striped\n- apple\n- Mango\nAmong the \
             candidates, is it this one?\nCandidate: zebra: striped\nAnswer:"
        )
    );
    assert!(prompts[1].ends_with("\nCandidate: apple\nAnswer:") && prompts[2].ends_with("\nCandidate: Mango\nAnswer:"));
    assert_eq!(prompts[3], format!("{text}\n\nQuestion: Does the evidence support a yes?\nAnswer:"));
}

#[test]
fn bench_compares_a_score_with_one_recorded_in_jevs_shape_or_as_a_list() {
    let home = Home::new("scores", json!({"yes": [["Level: warm", 0.8], ["Level: hot", 0.3]]}));
    let request = r#"{"state": "x", "questions": {"heat": {"type": "score", "criteria": ["cold", "warm", "hot"]}}}"#;
    let requests = home.root.join("requests.jsonl");
    std::fs::write(&requests, format!("{request}\n{request}\n{request}\n")).unwrap();
    // Norn answers 0.2, 0.5, 0.3; the recorded answers: jev's own line, the earlier program's list, and jev's shape 0.05 off
    let jevs = r#"{"model":"jev-latest","answers":{"heat":{"type":"score","score":1.1,"legend":{"0":"cold","1":"warm","2":"hot"},"probabilities":{"0":0.2,"1":0.5,"2":0.3},"confidence":0.4}},"usage":{"input_tokens":9,"output_tokens":0}}"#;
    let list = r#"{"ms": 12.5, "response": {"answers": {"heat": {"type": "score", "score": 1.1, "probabilities": [0.2, 0.5, 0.3], "confidence": 0.4}}}}"#;
    let off = r#"{"answers":{"heat":{"type":"score","probabilities":{"0":0.25,"1":0.45,"2":0.3}}}}"#;
    let answers = home.root.join("answers.jsonl");
    std::fs::write(&answers, format!("{jevs}\n{list}\n{off}\n")).unwrap();
    let output = run(norn(&home).args(["bench", "--direct", "--requests"]).arg(&requests).arg("--answers").arg(&answers), "");
    assert!(output.status.success(), "{} {}", out(&output), err(&output));
    let text = out(&output);
    let lines: Vec<&str> = text.lines().collect();
    assert!(lines[1].ends_with("largest difference 0.0000") && lines[2].ends_with("largest difference 0.0000"), "{text}");
    assert!(lines[3].ends_with("largest difference 0.0500"), "{text}");
    assert!(lines[5].ends_with("; 2 of 3 within 0.02"), "{text}");
}

/// The inode of an open socket, as /proc names it.
trait FdMetadata {
    fn as_fd_metadata(&self) -> std::fs::Metadata;
}

impl FdMetadata for UnixListener {
    fn as_fd_metadata(&self) -> std::fs::Metadata {
        std::fs::metadata(format!("/proc/self/fd/{}", self.as_raw_fd())).expect("the descriptor")
    }
}

#[test]
fn bench_times_the_latency_case_and_compares_a_file_of_requests_with_recorded_answers() {
    let home = Home::new("bench", sky_script());
    let output = run(norn(&home).args(["bench", "--direct", "--runs", "3"]), "");
    assert!(output.status.success(), "{}", err(&output));
    let text = out(&output);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 3, "{text}");
    assert!(lines[0].starts_with("first answer after ") && lines[0].contains("with a model server of its own"), "{text}");
    assert!(
        lines[1].starts_with("text 149 tokens, 3 questions (7 yes/no prompts): median ") && lines[1].ends_with("(3 runs after 3 warm-ups)"),
        "{text}"
    );
    assert_eq!(serde_json::from_str::<Value>(lines[2]).unwrap()["answers"].as_object().unwrap().len(), 3);
    assert_eq!(home.bodies("/completion").len(), 6, "three warm-ups and three timed runs");
    assert_eq!(home.starts().len(), 1);

    // three requests; the recorded answers differ by 0, by 0.01 and by 0.04
    let requests = [sky("Is the sky blue?"), sky("Is it raining?"), sky("Is it cold?")];
    let recorded = [0.99, 0.04, 0.54].map(|p| json!({"answers": {"q": {"type": "noul", "noul": p}}}));
    let write = |name: &str, lines: &[String]| {
        let path = home.root.join(name);
        std::fs::write(&path, lines.iter().map(|l| format!("{l}\n")).collect::<String>()).unwrap();
        path
    };
    let recorded = recorded.map(|answer| answer.to_string());
    let (requests_file, answers_file) = (write("requests.jsonl", &requests.map(|r| r.to_string())), write("answers.jsonl", &recorded));
    let output = run(norn(&home).args(["bench", "--direct", "--requests"]).arg(&requests_file).arg("--answers").arg(&answers_file), "");
    assert!(output.status.success(), "{}", err(&output));
    let text = out(&output);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 6, "{text}");
    assert!(lines[1].starts_with("1: ") && lines[1].ends_with(" ms, largest difference 0.0000"), "{text}");
    assert!(lines[2].ends_with(" ms, largest difference 0.0100") && lines[3].ends_with(" ms, largest difference 0.0400"), "{text}");
    assert!(lines[4].starts_with("3 requests, each timed once: median "), "{text}");
    assert_eq!(lines[5], "largest difference per request: median 0.010, 90th percentile 0.040, largest 0.040; 2 of 3 within 0.02");

    // without recorded answers: the times alone; with answers of another shape or count: said, and the end is 1
    let output = run(norn(&home).args(["bench", "--direct", "--requests"]).arg(&requests_file), "");
    assert!(output.status.success() && out(&output).lines().count() == 5 && !out(&output).contains("difference"));
    let other = write("other.jsonl", &[recorded[0].clone(), json!({"answers": {}}).to_string(), recorded[2].clone()]);
    let output = run(norn(&home).args(["bench", "--direct", "--requests"]).arg(&requests_file).arg("--answers").arg(&other), "");
    assert_eq!(output.status.code(), Some(1));
    assert!(out(&output).contains("2: ") && out(&output).contains("the recorded answer has another shape"));
    let short = write("short.jsonl", &recorded[..2]);
    let output = run(norn(&home).args(["bench", "--direct", "--requests"]).arg(&requests_file).arg("--answers").arg(&short), "");
    assert_eq!((output.status.code(), err(&output).as_str()), (Some(1), "norn: the answers file does not have one line per request\n"));

    // a model that does not answer ends the benchmark with the error
    home.script(json!({"fault": "status_500"}));
    let output = run(norn(&home).args(["bench", "--direct"]), "");
    assert_eq!(output.status.code(), Some(1));
    assert!(err(&output).starts_with("norn: no answer: {\"code\":\"engine\""), "{}", err(&output));
}
