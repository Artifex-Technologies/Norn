//! What the tests with the stand-in llama-server share: a made-up home for each test (a runtime folder, a "model" that
//! is the stand-in's script, the stand-in's log), and a few ways to look at processes. No test touches a real model,
//! the real llama-server, or anything of the account that runs it.
#![allow(dead_code)] // each test file uses its own part

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use norn::llama_server::Config;
use norn::Json;
use serde_json::Value;

/// The stand-in program, which cargo builds with the tests (`cargo test` builds the examples).
pub fn standin() -> PathBuf {
    let path = Path::new(env!("CARGO_BIN_EXE_norn")).parent().expect("the build folder").join("examples/standin-llama-server");
    assert!(path.is_file(), "{} is not built: run all the tests (`cargo test`), or `cargo build --examples` first", path.display());
    path
}

/// A made-up home, removed again when the test is over.
pub struct Home {
    pub root: PathBuf,
}

impl Home {
    /// A fresh one, with `script` for the stand-in (see examples/standin-llama-server.rs).
    pub fn new(name: &str, script: Value) -> Home {
        let root = std::env::temp_dir().join(format!("norn-t{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("run")).expect("a folder");
        let home = Home { root };
        home.script(script);
        home
    }

    /// Replaces the stand-in's script (read when it starts).
    pub fn script(&self, script: Value) {
        std::fs::write(self.model(), script.to_string()).expect("the script");
    }

    /// The "model": the stand-in's script.
    pub fn model(&self) -> PathBuf {
        self.root.join("jevos.gguf")
    }

    /// The runtime folder (what XDG_RUNTIME_DIR would be).
    pub fn runtime(&self) -> PathBuf {
        self.root.join("run")
    }

    /// Norn's folder in it.
    pub fn norn_dir(&self) -> PathBuf {
        self.runtime().join("norn")
    }

    /// An engine configuration for this home, with short waits.
    pub fn config(&self) -> Config {
        Config {
            program: standin(),
            model: self.model(),
            runtime_dir: self.norn_dir(),
            threads: None,
            start_timeout: Duration::from_secs(10),
            call_timeout: Duration::from_secs(10),
        }
    }

    /// Everything the stand-in wrote down.
    pub fn log(&self) -> Vec<Value> {
        let text = std::fs::read_to_string(format!("{}.log", self.model().display())).unwrap_or_default();
        text.lines().map(|line| serde_json::from_str(line).expect("a log line")).collect()
    }

    /// The stand-in's starts.
    pub fn starts(&self) -> Vec<Value> {
        self.log().into_iter().filter(|entry| entry["event"] == "start").collect()
    }

    /// The process ids of the stand-in's starts.
    pub fn pids(&self) -> Vec<u32> {
        self.starts().iter().map(|start| start["pid"].as_u64().expect("a pid") as u32).collect()
    }

    /// The bodies of the requests the stand-in got for `target`.
    pub fn bodies(&self, target: &str) -> Vec<Value> {
        self.log()
            .into_iter()
            .filter(|entry| entry["event"] == "request" && entry["target"] == target)
            .map(|entry| entry["body"].clone())
            .collect()
    }

    /// The private folders of model servers in Norn's folder.
    pub fn engine_folders(&self) -> Vec<PathBuf> {
        let Ok(entries) = std::fs::read_dir(self.norn_dir()) else { return vec![] };
        entries.flatten().map(|e| e.path()).filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("engine."))).collect()
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        // whatever a failed test left running ends before its folder goes
        for pid in self.pids() {
            if running(pid) {
                // SAFETY: the pid is one the stand-in wrote for itself in this test's own folder.
                unsafe { libc::kill(pid as i32, libc::SIGKILL) };
            }
        }
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// Whether a process is running (one that has ended and waits to be collected is not).
pub fn running(pid: u32) -> bool {
    match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        // the state is the field after the program's name in brackets
        Ok(stat) => stat.rsplit(')').next().is_some_and(|rest| !rest.trim_start().starts_with('Z')),
        Err(_) => false,
    }
}

/// Waits until `check` holds, at most `at_most`; whether it did.
pub fn until(at_most: Duration, mut check: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + at_most;
    loop {
        if check() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// A request from its text, its keys in the order written.
pub fn request(text: &str) -> Json {
    Json::parse(text.as_bytes()).expect("a request that is JSON")
}

/// The yes/no request the simple checks use.
pub fn sky(question: &str) -> Json {
    request(
        &serde_json::json!({"state": "The sky is clear and blue today.", "questions": {"q": {"type": "noul", "instructions": question}}})
            .to_string(),
    )
}

/// The stand-in's table for the simple checks.
pub fn sky_script() -> Value {
    serde_json::json!({"yes": [["Is the sky blue?", 0.99], ["Is it raining?", 0.03]]})
}
