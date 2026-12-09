//! The llama-server engine against the stand-in server (examples/standin-llama-server.rs): started on demand on a
//! private socket, asked once per request, stopped when told to rest, and never trusted: a server that ends, hangs or
//! answers nonsense is an error value and is not kept.
mod common;

use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::time::{Duration, Instant};

use common::{request, running, sky, sky_script, until, Home};
use norn::llama_server::LlamaServer;
use norn::{answer, bench, Code, Engine};
use serde_json::{json, Value};

fn noul(answer: &Value) -> f64 {
    answer["answers"]["q"]["noul"].as_f64().expect("P(yes)")
}

#[test]
fn a_request_is_answered_in_one_call_by_a_server_started_for_it() {
    let home = Home::new(
        "happy",
        json!({"yes": [
        ["Should this customer get a refund", 0.93], ["Candidate: shipping", 0.8], ["Candidate: billing", 0.15],
        ["Candidate: tech", 0.05], ["Level: annoyed", 0.9], ["Level: angry", 0.5], ["Level: furious", 0.1]]}),
    );
    let mut engine = LlamaServer::new(home.config());
    assert!(home.log().is_empty() && !home.norn_dir().exists(), "nothing runs before a request needs it");

    let got = answer(&mut engine, &bench::latency_case()).expect("an answer");
    assert_eq!(got["answers"]["refund"], json!({"type": "noul", "noul": 0.93}));
    assert_eq!(got["answers"]["team"]["choice"], "shipping");
    assert!((got["answers"]["team"]["probabilities"]["shipping"].as_f64().unwrap() - 0.8).abs() < 1e-9);
    assert!((got["answers"]["anger"]["score"].as_f64().unwrap() - 1.5).abs() < 1e-9);
    assert_eq!(got["answers"]["anger"]["legend"], json!({"0": "calm", "1": "annoyed", "2": "angry", "3": "furious"}));
    assert!((got["answers"]["anger"]["probabilities"]["1"].as_f64().unwrap() - 0.4).abs() < 1e-9);
    assert_eq!(got["usage"]["input_tokens"], 149); // the stand-in counts words, the real model 177 tokens

    // one start; one call for the seven prompts; each prompt the text and then its question, without a start token
    assert_eq!(home.starts().len(), 1);
    let calls = home.bodies("/completion");
    assert_eq!(calls.len(), 1);
    let call = &calls[0];
    let prompts: Vec<&str> = call["prompt"].as_array().expect("the prompts").iter().map(|p| p.as_str().unwrap()).collect();
    assert_eq!(prompts.len(), 7);
    let text = prompts[0].split("\n\nQuestion: ").next().unwrap();
    assert!(text.starts_with("<evidence>\nCustomer message") && text.ends_with("</evidence>"));
    assert!(prompts.iter().all(|p| p.starts_with(text) && p.ends_with("\nAnswer:")));
    // in the order the request has them: the yes/no question, the choice's three options, the score's three levels
    assert!(
        prompts[0].contains("get a refund for the mouse?")
            && prompts[2].ends_with("\nCandidate: shipping: deliveries, missing parcels, tracking\nAnswer:")
    );
    assert!(prompts[6].ends_with("\nLevel: furious\nAnswer:"));
    assert_eq!(call["grammar"], "root ::= \"0\" | \"1\"");
    assert_eq!((&call["n_predict"], &call["cache_prompt"], &call["stream"]), (&json!(1), &json!(true), &json!(false)));
    assert_eq!((&call["post_sampling_probs"], &call["n_probs"], &call["top_k"]), (&json!(true), &json!(40), &json!(40)));
    assert_eq!((&call["temperature"], &call["top_p"], &call["min_p"]), (&json!(1.0), &json!(1.0), &json!(0.0)));
    assert_eq!(home.bodies("/tokenize"), [json!({"content": text, "add_special": true, "parse_special": true})]);

    // on the CPU, offline, on a socket in a folder only this account can enter
    let start = &home.starts()[0];
    let args: Vec<&str> = start["args"].as_array().unwrap().iter().map(|a| a.as_str().unwrap()).collect();
    let after = |flag: &str| args.iter().position(|a| *a == flag).map(|at| args[at + 1]);
    assert_eq!(
        (after("--device"), after("--gpu-layers"), after("--ctx-size"), after("--parallel")),
        (Some("none"), Some("0"), Some("8192"), Some("1"))
    );
    assert!(args.contains(&"--offline") && args.contains(&"--no-webui") && !args.contains(&"--threads"));
    assert_eq!(after("--model").unwrap(), home.model().to_str().unwrap());
    assert_eq!(start["cuda"], "");
    let folders = home.engine_folders();
    assert_eq!(folders.len(), 1);
    let socket = folders[0].join("llama.sock");
    assert_eq!(after("--host").unwrap(), socket.to_str().unwrap());
    assert!(std::fs::symlink_metadata(&socket).unwrap().file_type().is_socket());
    let mode = |p: &std::path::Path| std::fs::symlink_metadata(p).unwrap().mode() & 0o777;
    assert_eq!((mode(&folders[0]), mode(&home.norn_dir())), (0o700, 0o700));

    // the next request uses the same server; dropping the engine ends it and removes its folder
    let got = answer(&mut engine, &sky("Is the sky blue?")).expect("an answer");
    assert_eq!(noul(&got), 0.5);
    assert_eq!(
        home.bodies("/completion")[1]["prompt"],
        "<evidence>\nThe sky is clear and blue today.\n</evidence>\n\nQuestion: Is the sky blue?\nAnswer:"
    );
    let pids = home.pids();
    assert_eq!(pids.len(), 1);
    assert!(running(pids[0]));
    drop(engine);
    assert!(!running(pids[0]) && home.engine_folders().is_empty());
}

#[test]
fn resting_stops_the_server_and_the_next_request_starts_one() {
    let home = Home::new("rest", sky_script());
    let mut engine = LlamaServer::new(home.config());
    engine.rest(); // nothing to stop yet
    assert_eq!(noul(&answer(&mut engine, &sky("Is the sky blue?")).unwrap()), 0.99);
    let first = home.pids()[0];
    engine.rest();
    assert!(!running(first) && home.engine_folders().is_empty(), "nothing of the model server is left while resting");
    assert_eq!(noul(&answer(&mut engine, &sky("Is it raining?")).unwrap()), 0.03);
    let pids = home.pids();
    assert_eq!(pids.len(), 2);
    assert!(running(pids[1]) && pids[0] != pids[1]);
}

#[test]
fn a_missing_model_or_program_is_an_error_that_says_what_to_do() {
    let home = Home::new("missing", json!({}));
    let mut config = home.config();
    config.model = home.root.join("no-such.gguf");
    let e = answer(&mut LlamaServer::new(config), &sky("Is the sky blue?")).expect_err("no model");
    assert_eq!(e.code, Code::NoModel);
    assert_eq!(
        e.message,
        format!(
            "the model is not at {}: `norn fetch` prints where to get it (Norn downloads nothing)",
            home.root.join("no-such.gguf").display()
        )
    );
    let mut config = home.config();
    config.model = home.root.clone(); // a folder is not a model
    assert_eq!(answer(&mut LlamaServer::new(config), &sky("?")).expect_err("no model").code, Code::NoModel);

    let mut config = home.config();
    config.program = home.root.join("no-llama-server");
    let e = answer(&mut LlamaServer::new(config), &sky("Is the sky blue?")).expect_err("no program");
    assert_eq!(e.code, Code::Engine);
    assert!(e.message.contains("install the package llama-cpp"), "{}", e.message);
    // a program that cannot be run
    let mut config = home.config();
    config.program = home.model();
    let e = answer(&mut LlamaServer::new(config), &sky("Is the sky blue?")).expect_err("not a program");
    assert!(e.code == Code::Engine && e.message.contains("did not start"), "{}", e.message);
    assert!(home.log().is_empty() && home.engine_folders().is_empty(), "nothing was started or left behind");
}

#[test]
fn a_server_that_ends_while_starting_or_never_gets_ready_is_an_error() {
    let home = Home::new("start", json!({"fault": "exit_at_start"}));
    let e = answer(&mut LlamaServer::new(home.config()), &sky("Is the sky blue?")).expect_err("ended");
    assert_eq!(e.code, Code::Engine);
    assert!(e.message.starts_with("llama-server ended while it started (exit status: 3)"), "{}", e.message);
    assert!(home.engine_folders().is_empty());

    // a model that takes a while to load is waited for
    let home = Home::new("loading", json!({"load_ms": 300, "yes": [["blue", 0.9]]}));
    let asked = Instant::now();
    assert_eq!(noul(&answer(&mut LlamaServer::new(home.config()), &sky("Is the sky blue?")).unwrap()), 0.9);
    assert!(asked.elapsed() >= Duration::from_millis(300));

    // one that takes longer than allowed is stopped
    let home = Home::new("never", json!({"load_ms": 60_000}));
    let mut config = home.config();
    config.start_timeout = Duration::from_millis(300);
    let mut engine = LlamaServer::new(config);
    let e = answer(&mut engine, &sky("Is the sky blue?")).expect_err("too slow");
    assert_eq!((e.code, e.message.as_str()), (Code::Timeout, "the model did not load in 0.3 s; its server was stopped"));
    assert!(!running(home.pids()[0]) && home.engine_folders().is_empty());
}

#[test]
fn a_server_that_answers_too_slowly_is_stopped_and_the_next_request_starts_a_new_one() {
    let home = Home::new("slow", json!({"answer_ms": 5_000}));
    let mut config = home.config();
    config.call_timeout = Duration::from_millis(300);
    let mut engine = LlamaServer::new(config);
    let asked = Instant::now();
    let e = answer(&mut engine, &sky("Is the sky blue?")).expect_err("too slow");
    assert_eq!((e.code, e.message.as_str()), (Code::Timeout, "the model did not answer in 0.3 s; its server was stopped"));
    assert!(asked.elapsed() < Duration::from_secs(3), "waited {:?}", asked.elapsed());
    assert!(!running(home.pids()[0]) && home.engine_folders().is_empty());

    home.script(sky_script());
    assert_eq!(noul(&answer(&mut engine, &sky("Is the sky blue?")).unwrap()), 0.99);
    assert_eq!(home.pids().len(), 2);
}

#[test]
fn a_server_that_dies_is_an_error_and_the_next_request_starts_a_new_one() {
    // in the middle of a request
    let home = Home::new("dies", json!({"fault": "die_once", "yes": [["blue", 0.99]]}));
    let mut engine = LlamaServer::new(home.config());
    let e = answer(&mut engine, &sky("Is the sky blue?")).expect_err("died");
    assert_eq!((e.code, e.message.as_str()), (Code::Engine, "llama-server ended (exit status: 4)"));
    assert!(home.engine_folders().is_empty());
    assert_eq!(noul(&answer(&mut engine, &sky("Is the sky blue?")).unwrap()), 0.99);
    assert_eq!(home.pids().len(), 2);

    // between two requests (ended from outside)
    let second = home.pids()[1];
    // SAFETY: the pid is the stand-in's, started by this test.
    unsafe { libc::kill(second as i32, libc::SIGKILL) };
    assert!(until(Duration::from_secs(5), || !running(second)));
    assert_eq!(noul(&answer(&mut engine, &sky("Is the sky blue?")).unwrap()), 0.99);
    assert_eq!(home.pids().len(), 3);
    assert_eq!(home.engine_folders().len(), 1, "the dead server's folder is gone, the new one's is there");
}

#[test]
fn an_answer_norn_cannot_read_is_an_error_and_the_server_is_not_kept() {
    for fault in ["not_json", "no_probabilities", "one_result_short", "bad_probability", "garbage_http", "half_answer"] {
        let home = Home::new(fault, json!({"fault": fault}));
        let mut engine = LlamaServer::new(home.config());
        let e = answer(&mut engine, &request(r#"{"state": "x", "questions": {"a": {}, "b": {}}}"#)).expect_err(fault);
        assert_eq!(e.code, Code::Engine, "{fault}: {}", e.message);
        assert!(e.message.ends_with("it was stopped"), "{fault}: {}", e.message);
        assert!(!running(home.pids()[0]) && home.engine_folders().is_empty(), "{fault}: the server stayed");
    }
}

#[test]
fn the_number_of_tokens_is_the_servers_count() {
    let home = Home::new("tokens", json!({}));
    let mut engine = LlamaServer::new(home.config());
    assert_eq!(engine.count("three words here").unwrap(), 4);
    assert_eq!(engine.yes_probabilities(&[]).unwrap(), Vec::<f64>::new());
    let home = Home::new("fixed", json!({"tokens": 4_321}));
    assert_eq!(LlamaServer::new(home.config()).count("anything").unwrap(), 4_321);
}

#[test]
fn a_request_the_server_refuses_is_an_error_and_the_server_stays() {
    let home = Home::new("refuses", json!({"fault": "status_500"}));
    let mut engine = LlamaServer::new(home.config());
    let e = answer(&mut engine, &sky("Is the sky blue?")).expect_err("refused");
    assert_eq!((e.code, e.message.as_str()), (Code::Engine, "llama-server refused the request (HTTP 500): the stand-in was told to fail"));
    assert!(running(home.pids()[0]));
    answer(&mut engine, &sky("Is the sky blue?")).expect_err("refused again");
    assert_eq!(home.pids().len(), 1, "the same server answered both");

    // a text the server finds too long for its context, whichever way it says so
    for fault in ["context", "truncated"] {
        let home = Home::new(fault, json!({"fault": fault}));
        let e = answer(&mut LlamaServer::new(home.config()), &sky("Is the sky blue?")).expect_err(fault);
        assert_eq!(
            (e.code, e.message.as_str()),
            (Code::TooLarge, "the text and its question do not fit the model's 8192 tokens"),
            "{fault}"
        );
    }
    // and one Norn counts as too long itself is never sent for answers
    let home = Home::new("long", json!({"tokens": 8_190}));
    let e = answer(&mut LlamaServer::new(home.config()), &sky("Is the sky blue?")).expect_err("too long");
    assert_eq!(e.code, Code::TooLarge);
    assert!(e.message.starts_with("the text is 8190 tokens"), "{}", e.message);
    assert!(home.bodies("/completion").is_empty());
}

#[test]
fn the_other_shapes_a_server_may_answer_in_are_read_the_same() {
    let asked = |state: &str| {
        let questions = r#"{"a": {"instructions": "first?"}, "b": {"instructions": "second?"}, "c": {"instructions": "third?"}}"#;
        request(&format!(r#"{{"state": "{state}", "questions": {questions}}}"#))
    };
    for shape in ["chunked", "logprobs", "shuffled", "crowded"] {
        let home = Home::new(shape, json!({"fault": shape, "yes": [["first?", 0.9], ["second?", 0.25], ["third?", 0.6]]}));
        let got = answer(&mut LlamaServer::new(home.config()), &asked("x")).unwrap_or_else(|e| panic!("{shape}: {e}"));
        for (name, want) in [("a", 0.9), ("b", 0.25), ("c", 0.6)] {
            let p = got["answers"][name]["noul"].as_f64().unwrap();
            assert!((p - want).abs() < 1e-9, "{shape}: {name} is {p}");
        }
    }
}

#[test]
fn a_chunked_answer_may_be_cut_inside_a_character() {
    // a text that is not ASCII, echoed in chunks that end inside a character (each length moves the cut by a byte or two)
    let home = Home::new("chunked-text", json!({"fault": "chunked", "yes": [["first?", 0.9]]}));
    let mut engine = LlamaServer::new(home.config());
    for padding in 0..4 {
        let state = format!("{}{}", "p".repeat(padding), "\u{20ac}\u{fc}".repeat(400));
        let asked = request(
            &json!({"state": state, "questions": {"a": {"instructions": "first?"}, "b": {"instructions": "second?"}, "c": {}}}).to_string(),
        );
        let got = answer(&mut engine, &asked).unwrap_or_else(|e| panic!("padding {padding}: {e}"));
        assert!((got["answers"]["a"]["noul"].as_f64().unwrap() - 0.9).abs() < 1e-9);
        let sent = &home.bodies("/completion")[padding]["prompt"][0];
        assert!(sent.as_str().unwrap().starts_with(&format!("<evidence>\n{state}\n</evidence>")), "the text arrived changed");
    }
    assert_eq!(home.starts().len(), 1, "the stand-in ended on a text that is not ASCII");
}

#[test]
fn folders_left_by_a_norn_that_is_gone_are_removed_at_the_next_start() {
    let home = Home::new("sweep", sky_script());
    std::fs::create_dir_all(home.norn_dir().join("engine.999999999.0")).unwrap(); // no such process
    std::fs::write(home.norn_dir().join("engine.999999999.0/llama.sock"), b"").unwrap();
    let mine = home.norn_dir().join(format!("engine.{}.other", std::process::id())); // this process: alive
    std::fs::create_dir_all(&mine).unwrap();
    std::fs::create_dir_all(home.norn_dir().join("engine.not-a-pid")).unwrap();
    std::fs::write(home.norn_dir().join("norn.sock"), b"").unwrap();
    let mut engine = LlamaServer::new(home.config());
    answer(&mut engine, &sky("Is the sky blue?")).unwrap();
    assert!(!home.norn_dir().join("engine.999999999.0").exists());
    assert!(mine.exists() && home.norn_dir().join("engine.not-a-pid").exists() && home.norn_dir().join("norn.sock").exists());
}

#[test]
fn the_server_ends_with_the_thread_that_started_it_even_when_nothing_stops_it() {
    let home = Home::new("orphan", sky_script());
    let config = home.config();
    std::thread::spawn(move || {
        let mut engine = LlamaServer::new(config);
        answer(&mut engine, &sky("Is the sky blue?")).unwrap();
        std::mem::forget(engine); // as if Norn were ended without a chance to stop its server
    })
    .join()
    .unwrap();
    let pid = home.pids()[0];
    assert!(until(Duration::from_secs(5), || !running(pid)), "the model server outlived what started it");
}

#[test]
fn a_runtime_folder_that_is_not_this_accounts_own_is_refused() {
    let home = Home::new("folder", sky_script());
    // Norn's folder is a link to somewhere else
    std::fs::create_dir_all(home.root.join("elsewhere")).unwrap();
    std::os::unix::fs::symlink(home.root.join("elsewhere"), home.norn_dir()).unwrap();
    let e = answer(&mut LlamaServer::new(home.config()), &sky("Is the sky blue?")).expect_err("refused");
    assert_eq!(e.code, Code::Engine);
    assert!(e.message.ends_with("is not a folder of this account"), "{}", e.message);
    assert!(home.log().is_empty());
    // a path too long for a socket
    let mut config = home.config();
    config.runtime_dir = home.root.join("r".repeat(90));
    std::fs::create_dir_all(&config.runtime_dir).unwrap();
    let e = answer(&mut LlamaServer::new(config), &sky("Is the sky blue?")).expect_err("refused");
    assert!(e.message.contains("too long for a socket's path"), "{}", e.message);
}
