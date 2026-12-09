//! The service: a Unix socket only this account can use, one JSON request per line in, one JSON answer per line out
//! (docs/CONTRACTS.md). Requests are answered one after another. The engine is asked to rest when nothing was asked for
//! the idle time; started by systemd for its socket, Norn then ends too, so nothing stays resident.
//!
//! A client is never trusted: a line has a size limit, a client that sends nothing is dropped after a short wait, and
//! whatever a line holds is answered with an answer or an error object, never with a crash.
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::{answer_line, paths, Code, Engine, Error, MAX_REQUEST_BYTES};

/// How the service waits.
#[derive(Debug, Clone)]
pub struct Options {
    /// With no request for this long, the engine rests.
    pub idle: Duration,
    /// Whether the service itself ends when idle (it does when systemd holds the socket and starts it again).
    pub exit_when_idle: bool,
    /// How long a client may take to send a line, and to take its answer.
    pub client_timeout: Duration,
}

impl Default for Options {
    fn default() -> Options {
        Options { idle: Duration::from_secs(60), exit_when_idle: false, client_timeout: Duration::from_secs(5) }
    }
}

/// The socket the service listens on: one Norn made (removed again when dropped), or the one systemd passed.
pub struct Socket {
    listener: UnixListener,
    made: Option<PathBuf>,
}

/// Numbers the sockets one process makes, so their staging folders never clash.
static MADE: AtomicUsize = AtomicUsize::new(0);

impl Socket {
    /// The socket systemd passed when it started Norn for one (`LISTEN_PID` names this process, `LISTEN_FDS` is 1);
    /// none when Norn was started another way. Call it once, before anything else opens a file.
    pub fn inherited() -> Result<Option<Socket>, String> {
        let (Ok(pid), Ok(count)) = (std::env::var("LISTEN_PID"), std::env::var("LISTEN_FDS")) else { return Ok(None) };
        if pid.parse::<u32>().ok() != Some(std::process::id()) {
            return Ok(None);
        }
        if count != "1" {
            return Err(format!("systemd passed {count} sockets: Norn listens on one"));
        }
        // SAFETY: by systemd's protocol, with LISTEN_PID naming this process and LISTEN_FDS=1, descriptor 3 is open and
        // this process's to own; nothing in Norn has opened a file before this call, so it is not one of Norn's own.
        let passed = unsafe { UnixListener::from_raw_fd(3) };
        passed.local_addr().map_err(|e| format!("what systemd passed is not a Unix socket: {e}"))?;
        // a copy that a program Norn starts does not inherit; the passed one would be
        let listener = passed.try_clone().map_err(|e| format!("the passed socket: {e}"))?;
        Ok(Some(Socket { listener, made: None }))
    }

    /// Makes the socket at `path`, mode 0600; its folder is made (mode 0700) when it is missing. A socket nobody
    /// answers on (left by a Norn that was ended) is replaced; one that is served is an error.
    pub fn bind(path: &Path) -> Result<Socket, String> {
        let failed = |e: io::Error| format!("{}: {e}", path.display());
        paths::fits_a_socket(path)?;
        let folder = path.parent().filter(|p| !p.as_os_str().is_empty()).ok_or_else(|| format!("{}: no folder", path.display()))?;
        if !folder.exists() {
            std::fs::DirBuilder::new().mode(0o700).create(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
        }
        match std::fs::symlink_metadata(path) {
            Ok(meta) if meta.file_type().is_socket() => match UnixStream::connect(path) {
                Ok(_) => return Err(format!("{} is already served", path.display())),
                Err(e) if e.kind() == io::ErrorKind::ConnectionRefused => std::fs::remove_file(path).map_err(failed)?,
                Err(e) => return Err(failed(e)),
            },
            Ok(_) => return Err(format!("{} is there and is not a socket", path.display())),
            Err(_) => {}
        }
        // bound inside a closed folder, given its mode there, then moved into place: at `path` the socket never has a
        // wider mode than 0600, whatever the umask
        let staging = folder.join(format!(".norn.{}.{}", std::process::id(), MADE.fetch_add(1, Ordering::Relaxed)));
        let staged = staging.join("s");
        paths::fits_a_socket(&staged)?;
        std::fs::DirBuilder::new().mode(0o700).create(&staging).map_err(|e| format!("{}: {e}", staging.display()))?;
        let bound = UnixListener::bind(&staged).and_then(|listener| {
            std::fs::set_permissions(&staged, std::fs::Permissions::from_mode(0o600))?;
            std::fs::rename(&staged, path)?;
            Ok(listener)
        });
        let _ = std::fs::remove_dir_all(&staging);
        Ok(Socket { listener: bound.map_err(failed)?, made: Some(path.to_path_buf()) })
    }
}

impl Drop for Socket {
    fn drop(&mut self) {
        if let Some(path) = &self.made {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Serves requests on the socket, one after another. Returns when idle if the options say so; otherwise only on an
/// error of the socket itself.
pub fn run<E: Engine + ?Sized>(socket: &Socket, engine: &mut E, options: &Options) -> io::Result<()> {
    socket.listener.set_nonblocking(true)?;
    let mut last = Instant::now();
    // nothing was asked yet, so the engine holds nothing
    let mut resting = true;
    loop {
        let wait = if resting && !options.exit_when_idle { None } else { Some(options.idle.saturating_sub(last.elapsed())) };
        if !readable(socket.listener.as_raw_fd(), wait)? {
            engine.rest();
            if options.exit_when_idle {
                return Ok(());
            }
            resting = true;
            continue;
        }
        match socket.listener.accept() {
            Ok((stream, _)) => {
                converse(stream, engine, options.client_timeout);
                last = Instant::now();
                resting = false;
            }
            // the client left again before it was taken
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted | io::ErrorKind::ConnectionAborted) => {}
            Err(e) => return Err(e),
        }
    }
}

/// Waits until a connection is there (true), or `wait` has passed (false); without a `wait`, as long as it takes.
fn readable(fd: RawFd, wait: Option<Duration>) -> io::Result<bool> {
    let deadline = wait.map(|w| Instant::now() + w);
    loop {
        let milliseconds = match deadline {
            None => -1,
            // rounded up, so the wait never ends before the deadline
            Some(deadline) => deadline.saturating_duration_since(Instant::now()).as_micros().div_ceil(1000).min(i32::MAX as u128) as i32,
        };
        let mut waiting = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
        // SAFETY: `waiting` is one valid pollfd, and the count given is one.
        match unsafe { libc::poll(&mut waiting, 1, milliseconds) } {
            0 if deadline.is_some_and(|d| Instant::now() >= d) => return Ok(false),
            0 => {}
            n if n > 0 => return Ok(true),
            _ => {
                let e = io::Error::last_os_error();
                if e.kind() != io::ErrorKind::Interrupted {
                    return Err(e);
                }
            }
        }
    }
}

/// What reading a line from a client gave.
enum Got {
    Line(Vec<u8>),
    TooLong,
    /// The client is done, went silent, or the connection broke.
    End,
}

/// One client: each line it sends is answered with a line, until it closes, goes silent, or sends a line over the limit.
fn converse<E: Engine + ?Sized>(mut stream: UnixStream, engine: &mut E, patience: Duration) {
    if stream.set_nonblocking(false).is_err() || stream.set_write_timeout(Some(patience)).is_err() {
        return;
    }
    let mut pending: Vec<u8> = vec![];
    loop {
        let mut answer = match line(&mut stream, &mut pending, Instant::now() + patience) {
            Got::Line(line) if line.iter().all(u8::is_ascii_whitespace) => continue,
            Got::Line(line) => answer_line(engine, &line),
            Got::TooLong => {
                // where this line ends is unknown, so the connection ends with the error
                let error = Error::new(Code::TooLarge, format!("a request is at most {MAX_REQUEST_BYTES} bytes"));
                let _ = stream.write_all(format!("{}\n", error.to_json()).as_bytes());
                return;
            }
            Got::End => return,
        };
        answer.push('\n');
        if stream.write_all(answer.as_bytes()).is_err() {
            return;
        }
    }
}

/// The client's next line (without its line end), all of it before `deadline`.
fn line(stream: &mut UnixStream, pending: &mut Vec<u8>, deadline: Instant) -> Got {
    let mut chunk = [0u8; 16 * 1024];
    loop {
        if let Some(end) = pending.iter().position(|b| *b == b'\n') {
            let mut line: Vec<u8> = pending.drain(..=end).collect();
            line.pop();
            return if line.len() > MAX_REQUEST_BYTES { Got::TooLong } else { Got::Line(line) };
        }
        if pending.len() > MAX_REQUEST_BYTES {
            return Got::TooLong;
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() || stream.set_read_timeout(Some(left)).is_err() {
            return Got::End;
        }
        match stream.read(&mut chunk) {
            // the end: a last line without a line end is still a request
            Ok(0) if pending.is_empty() => return Got::End,
            Ok(0) => return Got::Line(std::mem::take(pending)),
            Ok(n) => pending.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => return Got::End,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Scripted;
    use serde_json::{json, Value};
    use std::io::{BufRead, BufReader};
    use std::os::unix::fs::MetadataExt;
    use std::sync::{Arc, Mutex};

    /// A folder of its own for one test, removed with it.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Folder {
            let path = std::env::temp_dir().join(format!("norn-serve-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("a folder");
            Folder(path)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A stand-in engine the test can still look at while the service owns it.
    #[derive(Clone, Default)]
    struct Shared(Arc<Mutex<Scripted>>);

    impl Engine for Shared {
        fn count(&mut self, text: &str) -> Result<usize, Error> {
            self.0.lock().unwrap().count(text)
        }
        fn yes_probabilities(&mut self, prompts: &[String]) -> Result<Vec<f64>, Error> {
            self.0.lock().unwrap().yes_probabilities(prompts)
        }
        fn rest(&mut self) {
            self.0.lock().unwrap().rest()
        }
    }

    /// The service on a socket in `folder`, in a thread; what `run` returned comes back when it ends.
    fn service(folder: &Folder, options: Options) -> (PathBuf, Shared, std::thread::JoinHandle<io::Result<()>>) {
        let path = folder.0.join("norn/norn.sock");
        let socket = Socket::bind(&path).expect("a socket");
        let engine = Shared(Arc::new(Mutex::new(Scripted::new().yes("blue", 0.99).yes("raining", 0.03))));
        let mut served = engine.clone();
        let handle = std::thread::spawn(move || run(&socket, &mut served, &options));
        (path, engine, handle)
    }

    fn quick(idle: u64, exit_when_idle: bool) -> Options {
        Options { idle: Duration::from_millis(idle), exit_when_idle, client_timeout: Duration::from_millis(300) }
    }

    fn sky(question: &str) -> String {
        json!({"state": "The sky is clear and blue today.", "questions": {"q": {"type": "noul", "instructions": question}}}).to_string()
    }

    /// Sends the lines on one connection and reads an answer line for each.
    fn exchange(path: &Path, lines: &[String]) -> Vec<Value> {
        let mut stream = UnixStream::connect(path).expect("the service");
        stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        lines
            .iter()
            .map(|line| {
                stream.write_all(format!("{line}\n").as_bytes()).expect("sent");
                let mut answer = String::new();
                reader.read_line(&mut answer).expect("an answer line");
                assert!(answer.ends_with('\n'), "no whole line: {answer:?}");
                serde_json::from_str(&answer).expect("JSON")
            })
            .collect()
    }

    #[test]
    fn the_socket_is_made_for_this_account_only() {
        let folder = Folder::new("socket");
        let path = folder.0.join("norn/norn.sock");
        let socket = Socket::bind(&path).expect("a socket");
        let mode = |p: &Path| std::fs::symlink_metadata(p).unwrap().mode() & 0o777;
        assert!(std::fs::symlink_metadata(&path).unwrap().file_type().is_socket());
        assert_eq!((mode(&path), mode(path.parent().unwrap())), (0o600, 0o700));
        // nothing of the staging folder is left beside it
        let beside: Vec<_> = std::fs::read_dir(path.parent().unwrap()).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(beside, ["norn.sock"]);
        // a socket that is served is not taken over
        assert_eq!(Socket::bind(&path).err().unwrap(), format!("{} is already served", path.display()));
        drop(socket);
        assert!(!path.exists(), "the socket Norn made is removed with it");
    }

    #[test]
    fn a_socket_left_behind_is_replaced_and_anything_else_is_left_alone() {
        let folder = Folder::new("stale");
        let path = folder.0.join("norn.sock");
        drop(UnixListener::bind(&path).expect("a socket nobody listens on any more"));
        assert!(path.exists());
        let socket = Socket::bind(&path).expect("replaced");
        assert_eq!(std::fs::symlink_metadata(&path).unwrap().mode() & 0o777, 0o600);
        drop(socket);

        std::fs::write(&path, b"a file").unwrap();
        assert_eq!(Socket::bind(&path).err().unwrap(), format!("{} is there and is not a socket", path.display()));
        assert_eq!(std::fs::read(&path).unwrap(), b"a file");
        assert!(Socket::bind(&folder.0.join("a".repeat(120))).is_err());
        assert!(Socket::bind(&folder.0.join("no/such/norn.sock")).is_err());
    }

    #[test]
    fn each_line_is_answered_with_a_line_and_the_service_ends_when_idle() {
        let folder = Folder::new("lines");
        let (path, engine, service) = service(&folder, quick(400, true));
        // two requests on one connection, then one on its own
        let answers = exchange(&path, &[sky("Is the sky blue?"), sky("Is it raining?")]);
        assert_eq!(answers[0]["answers"]["q"], json!({"type": "noul", "noul": 0.99}));
        assert_eq!(answers[1]["answers"]["q"], json!({"type": "noul", "noul": 0.03}));
        assert_eq!(exchange(&path, &[sky("Is it cold?")])[0]["answers"]["q"]["noul"], 0.5);
        assert_eq!(engine.0.lock().unwrap().rests, 0);
        let asked = Instant::now();
        service.join().unwrap().expect("ended idle");
        let waited = asked.elapsed();
        assert!(waited >= Duration::from_millis(350) && waited < Duration::from_secs(5), "ended after {waited:?}");
        assert_eq!(engine.0.lock().unwrap().rests, 1);
        assert!(!path.exists());
    }

    #[test]
    fn a_wrong_line_gets_an_error_and_the_next_one_its_answer() {
        let folder = Folder::new("wrong");
        let (path, engine, service) = service(&folder, quick(300, true));
        let lines = ["not json".to_string(), "{\"state\": 1}".to_string(), "\u{0}\u{1f}".to_string(), sky("Is the sky blue?")];
        let answers = exchange(&path, &lines);
        assert_eq!(answers[0], json!({"error": {"code": "bad_request", "message": "the request is not JSON"}}));
        assert_eq!(answers[1], json!({"error": {"code": "bad_request", "message": "no \"questions\" object"}}));
        assert_eq!(answers[2]["error"]["code"], "bad_request");
        assert_eq!(answers[3]["answers"]["q"]["noul"], 0.99);
        // blank lines are skipped, and a last line without a line end is still answered
        let mut stream = UnixStream::connect(&path).unwrap();
        stream.write_all(format!("\n  \r\n{}", sky("Is it raining?")).as_bytes()).unwrap();
        stream.shutdown(std::net::Shutdown::Write).unwrap();
        let mut all = String::new();
        stream.read_to_string(&mut all).unwrap();
        assert_eq!(all.matches('\n').count(), 1);
        assert_eq!(serde_json::from_str::<Value>(&all).unwrap()["answers"]["q"]["noul"], 0.03);
        assert_eq!(engine.0.lock().unwrap().prompts.len(), 2, "only the two real requests reached the engine");
        service.join().unwrap().unwrap();
    }

    #[test]
    fn a_line_over_the_limit_is_refused_and_the_connection_closed() {
        let folder = Folder::new("large");
        let (path, engine, service) = service(&folder, quick(300, true));
        let mut stream = UnixStream::connect(&path).unwrap();
        // no line end in sight: the service must not wait for one, or keep reading
        let writer = std::thread::spawn({
            let mut stream = stream.try_clone().unwrap();
            move || {
                let block = vec![b'a'; 64 * 1024];
                for _ in 0..64 {
                    if stream.write_all(&block).is_err() {
                        return true; // the service closed: the rest was not read
                    }
                }
                false
            }
        });
        let mut all = String::new();
        let _ = stream.read_to_string(&mut all);
        assert_eq!(all, "{\"error\":{\"code\":\"too_large\",\"message\":\"a request is at most 262144 bytes\"}}\n");
        assert!(writer.join().unwrap(), "four megabytes were taken");
        // a whole line just over the limit, sent at once, is refused the same way
        let mut stream = UnixStream::connect(&path).unwrap();
        let sender = std::thread::spawn({
            let mut stream = stream.try_clone().unwrap();
            move || drop(stream.write_all(format!("{}\n", "b".repeat(MAX_REQUEST_BYTES + 1)).as_bytes()))
        });
        let mut all = String::new();
        let _ = stream.read_to_string(&mut all);
        sender.join().unwrap();
        assert!(all.contains("\"too_large\""), "{all}");
        // and one of exactly the limit is read whole (it is not a request, so it is a bad one)
        let answers = exchange(&path, &["c".repeat(MAX_REQUEST_BYTES)]);
        assert_eq!(answers[0]["error"]["code"], "bad_request");
        assert!(engine.0.lock().unwrap().prompts.is_empty());
        service.join().unwrap().unwrap();
    }

    #[test]
    fn a_silent_client_is_dropped_so_the_next_one_is_served() {
        let folder = Folder::new("silent");
        let (path, _engine, service) = service(&folder, quick(1_500, true));
        // one client connects and says nothing, one sends half a line and stops
        let mut silent = UnixStream::connect(&path).unwrap();
        let mut half = UnixStream::connect(&path).unwrap();
        half.write_all(b"{\"state\": \"never finished").unwrap();
        let asked = Instant::now();
        let answers = exchange(&path, &[sky("Is the sky blue?")]);
        assert_eq!(answers[0]["answers"]["q"]["noul"], 0.99);
        let waited = asked.elapsed();
        assert!(waited >= Duration::from_millis(500) && waited < Duration::from_secs(4), "served after {waited:?}");
        // both were closed without an answer
        let mut nothing = String::new();
        assert_eq!(silent.read_to_string(&mut nothing).unwrap(), 0);
        assert_eq!(half.read_to_string(&mut nothing).unwrap(), 0);
        service.join().unwrap().unwrap();
    }

    #[test]
    fn started_by_hand_the_service_stays_and_only_the_engine_rests() {
        let folder = Folder::new("stays");
        let (path, engine, _service) = service(&folder, quick(200, false));
        // nothing asked yet: nothing to rest
        std::thread::sleep(Duration::from_millis(400));
        assert_eq!(engine.0.lock().unwrap().rests, 0);
        exchange(&path, &[sky("Is the sky blue?")]);
        std::thread::sleep(Duration::from_millis(600));
        assert_eq!(engine.0.lock().unwrap().rests, 1, "rested once after the idle time, not again while resting");
        // still there for the next request, which wakes the engine, and it rests again after
        assert_eq!(exchange(&path, &[sky("Is it raining?")])[0]["answers"]["q"]["noul"], 0.03);
        std::thread::sleep(Duration::from_millis(600));
        assert_eq!(engine.0.lock().unwrap().rests, 2);
    }

    #[test]
    fn an_engine_error_is_the_answer_and_the_service_goes_on() {
        let folder = Folder::new("failing");
        let path = folder.0.join("norn.sock");
        let socket = Socket::bind(&path).unwrap();
        let service = std::thread::spawn(move || {
            let mut engine = Scripted::new().failing(Error::new(Code::NoModel, "the model is not at /models/jevos.gguf"));
            run(&socket, &mut engine, &quick(300, true))
        });
        let answers = exchange(&path, &[sky("Is the sky blue?"), sky("Is it raining?")]);
        let want = json!({"error": {"code": "no_model", "message": "the model is not at /models/jevos.gguf"}});
        assert_eq!(answers, [want.clone(), want]);
        service.join().unwrap().unwrap();
    }
}
