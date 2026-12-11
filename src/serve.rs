//! The service: a Unix socket only this account can use, one JSON request per line in, one JSON answer per line out
//! (docs/CONTRACTS.md). The engine answers one request at a time; the connections take turns, one request each. The
//! engine is asked to rest when nothing was asked for the idle time; started by systemd for its socket, Norn then ends
//! too, so nothing stays resident.
//!
//! A client is never trusted: a line has a size limit, each connection has its own short wait for a line (a silent one
//! holds no other; the time the engine spends on others is not held against it: every connection is read once more
//! after the engine's turns, and only one that has no whole line then, past its deadline, is closed), a client that closed its connection is not answered, and whatever a line holds is answered with an
//! answer or an error object, never with a crash. Two services never share a socket: the one that binds it holds a lock
//! on its folder for as long as it runs.
use std::fs::File;
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::{answer_line, paths, Code, Engine, Error, MAX_REQUEST_BYTES};

/// The most connections served at once; more wait in the socket's queue until one is closed.
pub const MAX_CLIENTS: usize = 32;

/// How the service waits.
#[derive(Debug, Clone)]
pub struct Options {
    /// With no request for this long, the engine rests.
    pub idle: Duration,
    /// Whether the service itself ends when idle (it does when systemd holds the socket and starts it again).
    pub exit_when_idle: bool,
    /// How long a connection may take to send a whole line (from when it is taken, and again after each answer).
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
    made: Option<Made>,
}

/// A socket Norn made: where, which file it is, and the lock on its folder, held for as long as the socket lives.
struct Made {
    path: PathBuf,
    device: u64,
    inode: u64,
    _lock: File,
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

    /// Makes the socket at `path`, mode 0600; its folder is made (mode 0700) when it is missing. First the folder is
    /// locked (flock), for as long as the socket lives: while another Norn holds it, this is an error, whatever is at
    /// `path`. A socket nobody answers on (left by a Norn that was ended) is replaced; one that is served is an error.
    pub fn bind(path: &Path) -> Result<Socket, String> {
        let failed = |e: io::Error| format!("{}: {e}", path.display());
        paths::fits_a_socket(path)?;
        let folder = path.parent().filter(|p| !p.as_os_str().is_empty()).ok_or_else(|| format!("{}: no folder", path.display()))?;
        if !folder.exists() {
            std::fs::DirBuilder::new().mode(0o700).create(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
        }
        let lock = lock(folder).map_err(|e| match e.kind() {
            io::ErrorKind::WouldBlock => format!("{} is taken: another norn serve holds {}", path.display(), folder.display()),
            _ => format!("{}: {e}", folder.display()),
        })?;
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
            let meta = std::fs::symlink_metadata(&staged)?;
            std::fs::rename(&staged, path)?;
            Ok((listener, meta))
        });
        let _ = std::fs::remove_dir_all(&staging);
        let (listener, meta) = bound.map_err(failed)?;
        Ok(Socket { listener, made: Some(Made { path: path.to_path_buf(), device: meta.dev(), inode: meta.ino(), _lock: lock }) })
    }
}

/// The folder, open and locked for this process alone (`WouldBlock` when another holds it). The lock ends when the
/// file is closed, or the process ends however it ends; a program Norn starts does not inherit it.
fn lock(folder: &Path) -> io::Result<File> {
    let file = std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECTORY).open(folder)?;
    // SAFETY: the descriptor is open for as long as `file` lives; flock touches no memory.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(file)
}

impl Drop for Socket {
    fn drop(&mut self) {
        // only the socket this one bound: a file put in its place since is someone else's
        if let Some(made) = &self.made {
            if std::fs::symlink_metadata(&made.path).is_ok_and(|m| m.dev() == made.device && m.ino() == made.inode) {
                let _ = std::fs::remove_file(&made.path);
            }
        }
    }
}

/// Serves requests on the socket, one at a time: each connection with a whole line waiting gets one answer, in the
/// order the connections were taken, before any gets a second. Returns when idle if the options say so; otherwise only
/// on an error of the socket itself.
pub fn run<E: Engine + ?Sized>(socket: &Socket, engine: &mut E, options: &Options) -> io::Result<()> {
    socket.listener.set_nonblocking(true)?;
    let patience = options.client_timeout;
    let mut clients: Vec<Client> = vec![];
    let mut last = Instant::now();
    // nothing was asked yet, so the engine holds nothing
    let mut resting = true;
    loop {
        let idle_at = (clients.is_empty() && !(resting && !options.exit_when_idle)).then(|| last + options.idle);
        // a line already read waits for nothing new
        let deadline = match clients.iter().any(Client::ready) {
            true => Some(Instant::now()),
            false => clients.iter().map(|c| c.deadline).chain(idle_at).min(),
        };
        let listening = clients.len() < MAX_CLIENTS;
        let mut fds: Vec<libc::pollfd> = clients.iter().map(|c| watch(c.stream.as_raw_fd())).collect();
        if listening {
            fds.push(watch(socket.listener.as_raw_fd()));
        }
        if !wait(&mut fds, deadline)? && clients.is_empty() && idle_at.is_some_and(|at| Instant::now() >= at) {
            engine.rest();
            if options.exit_when_idle {
                return Ok(());
            }
            resting = true;
            continue;
        }
        for (client, fd) in clients.iter_mut().zip(&fds) {
            if fd.revents != 0 {
                client.fill();
            }
        }
        if listening && fds.last().is_some_and(|fd| fd.revents != 0) {
            while clients.len() < MAX_CLIENTS {
                match socket.listener.accept() {
                    Ok((stream, _)) => {
                        if stream.set_nonblocking(true).is_ok() {
                            let mut client =
                                Client { stream, pending: vec![], deadline: Instant::now() + patience, ended: false, done: false };
                            client.fill();
                            clients.push(client);
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                    // the client left again before it was taken
                    Err(e) if matches!(e.kind(), io::ErrorKind::Interrupted | io::ErrorKind::ConnectionAborted) => {}
                    Err(e) => return Err(e),
                }
            }
        }
        for client in clients.iter_mut() {
            if client.answer_next(engine, patience) {
                resting = false;
            }
        }
        if !clients.is_empty() {
            last = Instant::now();
        }
        // the engine's time counts against no one unread: what came in while it worked (a next line, or the rest of a
        // half one) is read now, after the time is taken, so a client is dropped as silent only when a read made at or
        // after its deadline found no whole line
        let now = Instant::now();
        for client in clients.iter_mut() {
            client.fill();
        }
        clients.retain(|c| !c.done && (c.ready() || now < c.deadline));
    }
}

fn watch(fd: RawFd) -> libc::pollfd {
    libc::pollfd { fd, events: libc::POLLIN, revents: 0 }
}

/// Waits until one of `fds` has an event (true), or `deadline` has passed (false); without a `deadline`, as long as it
/// takes.
fn wait(fds: &mut [libc::pollfd], deadline: Option<Instant>) -> io::Result<bool> {
    loop {
        let milliseconds = match deadline {
            None => -1,
            // rounded up, so the wait never ends before the deadline
            Some(deadline) => deadline.saturating_duration_since(Instant::now()).as_micros().div_ceil(1000).min(i32::MAX as u128) as i32,
        };
        // SAFETY: `fds` is a slice of valid pollfds, and the count given is its length.
        match unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, milliseconds) } {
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

/// Whether the client closed its connection. One that only ended its sending (shutdown) still reads its answer, and
/// is not closed.
fn closed(stream: &UnixStream) -> bool {
    let mut probe = libc::pollfd { fd: stream.as_raw_fd(), events: 0, revents: 0 };
    // SAFETY: `probe` is one valid pollfd, the count given is one, and poll does not wait.
    let polled = unsafe { libc::poll(&mut probe, 1, 0) };
    polled > 0 && probe.revents & (libc::POLLHUP | libc::POLLERR) != 0
}

/// What a client's next line is.
enum Got {
    Line(Vec<u8>),
    TooLong,
    /// The client is done sending.
    End,
}

/// One connection: what it sent that is not answered yet, and until when it may take to send a whole line.
struct Client {
    stream: UnixStream,
    pending: Vec<u8>,
    deadline: Instant,
    /// The client ended its sending.
    ended: bool,
    /// The connection is to be closed.
    done: bool,
}

impl Client {
    /// Reads what the client sent, without waiting; never much past the size limit.
    fn fill(&mut self) {
        let mut chunk = [0u8; 16 * 1024];
        while !self.ended && !self.done && self.pending.len() <= MAX_REQUEST_BYTES {
            match self.stream.read(&mut chunk) {
                Ok(0) => self.ended = true,
                Ok(n) => self.pending.extend_from_slice(&chunk[..n]),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => return,
                Err(_) => self.done = true,
            }
        }
    }

    /// Whether [`Client::next`] has something: a line, a line over the limit, or the end.
    fn ready(&self) -> bool {
        self.ended || self.pending.len() > MAX_REQUEST_BYTES || self.pending.contains(&b'\n')
    }

    /// The client's next line (without its line end), when a whole one is there.
    fn next(&mut self) -> Option<Got> {
        if let Some(end) = self.pending.iter().position(|b| *b == b'\n') {
            let mut line: Vec<u8> = self.pending.drain(..=end).collect();
            line.pop();
            return Some(if line.len() > MAX_REQUEST_BYTES { Got::TooLong } else { Got::Line(line) });
        }
        if self.pending.len() > MAX_REQUEST_BYTES {
            return Some(Got::TooLong);
        }
        match self.ended {
            // the end: a last line without a line end is still a request
            true if self.pending.is_empty() => Some(Got::End),
            true => Some(Got::Line(std::mem::take(&mut self.pending))),
            false => None,
        }
    }

    /// Answers the client's next line when a whole one is there; whether the engine was asked.
    fn answer_next<E: Engine + ?Sized>(&mut self, engine: &mut E, patience: Duration) -> bool {
        while !self.done {
            let line = match self.next() {
                None => return false,
                Some(Got::Line(line)) if line.iter().all(u8::is_ascii_whitespace) => continue,
                Some(Got::Line(line)) => line,
                Some(Got::TooLong) => {
                    // where this line ends is unknown, so the connection ends with the error
                    let error = Error::new(Code::TooLarge, format!("a request is at most {MAX_REQUEST_BYTES} bytes"));
                    let _ = self.stream.write_all(format!("{}\n", error.to_json()).as_bytes());
                    self.done = true;
                    return false;
                }
                Some(Got::End) => {
                    self.done = true;
                    return false;
                }
            };
            // nobody is there for the answer: the request never reaches the engine
            if closed(&self.stream) {
                self.done = true;
                return false;
            }
            let mut answer = answer_line(engine, &line);
            answer.push('\n');
            // an answer is small: one the connection cannot take at once is for a client that does not read them
            if self.stream.write_all(answer.as_bytes()).is_err() {
                self.done = true;
            }
            self.deadline = Instant::now() + patience;
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Scripted;
    use serde_json::{json, Value};
    use std::io::{BufRead, BufReader};
    use std::os::unix::fs::MetadataExt;
    use std::sync::{mpsc, Arc, Mutex};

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
        assert!(Socket::bind(&path).err().unwrap().starts_with(&format!("{} is taken", path.display())));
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
    fn a_silent_client_does_not_hold_the_next_one_and_is_dropped_after_its_own_wait() {
        let folder = Folder::new("silent");
        let patience = Duration::from_millis(2_000);
        let (path, _engine, service) = service(&folder, Options { client_timeout: patience, ..quick(300, true) });
        // one client connects and says nothing, one sends half a line and stops, one is answered and stays connected
        let mut silent = UnixStream::connect(&path).unwrap();
        let mut half = UnixStream::connect(&path).unwrap();
        half.write_all(b"{\"state\": \"never finished").unwrap();
        let opened = Instant::now();
        let mut kept = UnixStream::connect(&path).unwrap();
        kept.write_all(format!("{}\n", sky("Is it raining?")).as_bytes()).unwrap();
        let mut reader = BufReader::new(kept.try_clone().unwrap());
        let mut answer = String::new();
        reader.read_line(&mut answer).unwrap();
        assert_eq!(serde_json::from_str::<Value>(&answer).unwrap()["answers"]["q"]["noul"], 0.03);
        // none of the three holds a new client
        let asked = Instant::now();
        let answers = exchange(&path, &[sky("Is the sky blue?")]);
        assert_eq!(answers[0]["answers"]["q"]["noul"], 0.99);
        let waited = opened.elapsed();
        assert!(waited < Duration::from_millis(1_000), "served after {waited:?} ({:?} for the last)", asked.elapsed());
        // each was closed without (another) answer once its own wait had passed
        for client in [&mut silent, &mut half, &mut kept] {
            client.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            let mut nothing = String::new();
            assert_eq!(client.read_to_string(&mut nothing).unwrap(), 0);
        }
        let closed = opened.elapsed();
        assert!(closed >= Duration::from_millis(1_900) && closed < Duration::from_secs(6), "closed after {closed:?}");
        service.join().unwrap().unwrap();
    }

    /// A stand-in engine that stops on a question with "Hold" in it until the test lets it go.
    struct Held {
        inner: Shared,
        entered: mpsc::Sender<()>,
        release: mpsc::Receiver<()>,
    }

    impl Engine for Held {
        fn count(&mut self, text: &str) -> Result<usize, Error> {
            self.inner.count(text)
        }
        fn yes_probabilities(&mut self, prompts: &[String]) -> Result<Vec<f64>, Error> {
            if prompts.iter().any(|p| p.contains("Hold")) {
                self.entered.send(()).unwrap();
                self.release.recv().unwrap();
            }
            self.inner.yes_probabilities(prompts)
        }
        fn rest(&mut self) {
            self.inner.rest()
        }
    }

    /// The service with an engine that is held on its first request; the test's ends of the hold come back.
    fn held_service(folder: &Folder) -> (PathBuf, Shared, mpsc::Receiver<()>, mpsc::Sender<()>, std::thread::JoinHandle<io::Result<()>>) {
        let path = folder.0.join("norn.sock");
        let socket = Socket::bind(&path).expect("a socket");
        let inner = Shared(Arc::new(Mutex::new(Scripted::new().yes("blue", 0.99).yes("raining", 0.03))));
        let ((entered, entered_here), (release_here, release)) = (mpsc::channel(), mpsc::channel());
        let mut engine = Held { inner: inner.clone(), entered, release };
        let handle = std::thread::spawn(move || run(&socket, &mut engine, &quick(300, true)));
        (path, inner, entered_here, release_here, handle)
    }

    fn send(path: &Path, line: &str) -> UnixStream {
        let mut stream = UnixStream::connect(path).expect("the service");
        stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        stream.write_all(format!("{line}\n").as_bytes()).expect("sent");
        stream
    }

    fn answer_on(stream: &UnixStream) -> Value {
        let mut answer = String::new();
        BufReader::new(stream).read_line(&mut answer).expect("an answer line");
        serde_json::from_str(&answer).expect("JSON")
    }

    #[test]
    fn a_request_whose_client_closed_never_reaches_the_engine_and_the_next_client_is_answered() {
        let folder = Folder::new("closed");
        let (path, engine, entered, release, service) = held_service(&folder);
        let first = send(&path, &sky("Hold on?"));
        entered.recv_timeout(Duration::from_secs(10)).expect("the engine is held");
        // while the engine works, one caller sends its request and gives up; the next one waits for its answer
        drop(send(&path, &sky("Is it raining?")));
        let next = send(&path, &sky("Is the sky blue?"));
        // a caller that only ended its sending is still answered
        let ended = send(&path, &sky("Is the sky blue, still?"));
        ended.shutdown(std::net::Shutdown::Write).unwrap();
        release.send(()).unwrap();
        assert_eq!(answer_on(&first)["answers"]["q"]["noul"], 0.5);
        assert_eq!(answer_on(&next)["answers"]["q"]["noul"], 0.99);
        assert_eq!(answer_on(&ended)["answers"]["q"]["noul"], 0.99);
        service.join().unwrap().unwrap();
        let prompts = engine.0.lock().unwrap().prompts.clone();
        assert!(!prompts.iter().any(|p| p.contains("raining")), "the closed client's request was asked: {prompts:?}");
        assert_eq!(prompts.len(), 3);
    }

    #[test]
    fn a_client_with_many_requests_takes_turns_with_the_others() {
        let folder = Folder::new("turns");
        let (path, engine, entered, release, service) = held_service(&folder);
        let questions: Vec<String> = ["Hold on?", "One?", "Two?", "Three?", "Four?"].iter().map(|q| sky(q)).collect();
        let busy = send(&path, &questions.join("\n"));
        entered.recv_timeout(Duration::from_secs(10)).expect("the engine is held");
        let other = send(&path, &sky("Is the sky blue?"));
        release.send(()).unwrap();
        assert_eq!(answer_on(&other)["answers"]["q"]["noul"], 0.99);
        let mut reader = BufReader::new(&busy);
        for _ in &questions {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert!(line.contains("\"noul\":0.5"), "{line}");
        }
        drop((busy, other));
        service.join().unwrap().unwrap();
        let prompts = engine.0.lock().unwrap().prompts.clone();
        let at = prompts.iter().position(|p| p.contains("Is the sky blue?")).expect("asked");
        assert!(at <= 2, "the other client waited for {at} requests of the busy one");
    }

    #[test]
    fn a_next_line_sent_while_the_engine_works_for_another_is_answered_after_the_wait_has_passed() {
        let folder = Folder::new("next-line");
        let (path, engine, entered, release, service) = held_service(&folder);
        // answered once: its wait for a next line (300 ms) starts now
        let mut first = send(&path, &sky("Is the sky blue?"));
        assert_eq!(answer_on(&first)["answers"]["q"]["noul"], 0.99);
        let other = send(&path, &sky("Hold on?"));
        entered.recv_timeout(Duration::from_secs(10)).expect("the engine is held");
        // the next line comes in time, but the engine is busy far past the wait
        first.write_all(format!("{}\n", sky("Is it raining?")).as_bytes()).unwrap();
        std::thread::sleep(Duration::from_millis(700));
        release.send(()).unwrap();
        assert_eq!(answer_on(&other)["answers"]["q"]["noul"], 0.5);
        assert_eq!(answer_on(&first)["answers"]["q"]["noul"], 0.03);
        drop((first, other));
        service.join().unwrap().unwrap();
        assert_eq!(engine.0.lock().unwrap().prompts.len(), 3);
    }

    #[test]
    fn a_half_line_finished_while_the_engine_works_for_another_is_answered_after_the_wait_has_passed() {
        let folder = Folder::new("half-line");
        let (path, engine, entered, release, service) = held_service(&folder);
        let line = sky("Is it raining?");
        let (start, rest) = line.split_at(line.len() / 2);
        let mut half = UnixStream::connect(&path).unwrap();
        half.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        half.write_all(start.as_bytes()).unwrap();
        // taken by the service with half a line: its wait (300 ms) starts
        std::thread::sleep(Duration::from_millis(100));
        let other = send(&path, &sky("Hold on?"));
        entered.recv_timeout(Duration::from_secs(10)).expect("the engine is held");
        half.write_all(format!("{rest}\n").as_bytes()).unwrap();
        std::thread::sleep(Duration::from_millis(700));
        release.send(()).unwrap();
        assert_eq!(answer_on(&other)["answers"]["q"]["noul"], 0.5);
        assert_eq!(answer_on(&half)["answers"]["q"]["noul"], 0.03);
        drop((half, other));
        service.join().unwrap().unwrap();
        assert_eq!(engine.0.lock().unwrap().prompts.len(), 2);
    }

    #[test]
    fn a_second_server_is_refused_while_the_first_holds_the_folder() {
        let folder = Folder::new("twice");
        let path = folder.0.join("norn/norn.sock");
        let first = Socket::bind(&path).expect("a socket");
        // as if the first were still between its look at the path and its socket's move into place
        std::fs::remove_file(&path).unwrap();
        let second = Socket::bind(&path);
        assert_eq!(
            second.err().expect("refused"),
            format!("{} is taken: another norn serve holds {}", path.display(), path.parent().unwrap().display())
        );
        drop(first);
        // once the first is gone, the folder is free again
        drop(Socket::bind(&path).expect("free again"));
    }

    #[test]
    fn of_servers_started_at_once_one_binds() {
        let folder = Folder::new("race");
        let path = folder.0.join("norn/norn.sock");
        std::fs::DirBuilder::new().mode(0o700).create(path.parent().unwrap()).unwrap();
        let start = Arc::new(std::sync::Barrier::new(8));
        let tries: Vec<_> = (0..8)
            .map(|_| {
                let (path, start) = (path.clone(), start.clone());
                std::thread::spawn(move || {
                    start.wait();
                    Socket::bind(&path)
                })
            })
            .collect();
        let results: Vec<Result<Socket, String>> = tries.into_iter().map(|t| t.join().unwrap()).collect();
        let bound = results.iter().filter(|r| r.is_ok()).count();
        assert_eq!(bound, 1, "{:?}", results.iter().filter_map(|r| r.as_ref().err()).collect::<Vec<_>>());
    }

    #[test]
    fn a_server_removes_only_the_socket_it_bound() {
        let folder = Folder::new("theirs");
        let path = folder.0.join("norn.sock");
        let socket = Socket::bind(&path).expect("a socket");
        // another socket was moved into its place (what a second server's bind did)
        let other = folder.0.join("other.sock");
        let _listener = UnixListener::bind(&other).unwrap();
        std::fs::rename(&other, &path).unwrap();
        let theirs = std::fs::symlink_metadata(&path).unwrap().ino();
        drop(socket);
        assert_eq!(std::fs::symlink_metadata(&path).expect("left alone").ino(), theirs);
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
