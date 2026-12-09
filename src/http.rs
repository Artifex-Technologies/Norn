//! A very small HTTP/1.1 client over a Unix socket, for the one server Norn talks to (llama.cpp's, on its private
//! socket): one request per connection, the answer read by Content-Length, in chunks, or to the end of the connection.
//! Everything has a deadline and a size limit, and what the server sends is never trusted to be well formed.
use std::io::{self, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::Instant;

/// The longest status line and headers together.
const MAX_HEAD: usize = 16 * 1024;

/// An answer: its status and its body.
#[derive(Debug)]
pub(crate) struct Response {
    pub status: u16,
    pub body: Vec<u8>,
}

/// Why there is no answer.
#[derive(Debug)]
pub(crate) enum Failure {
    /// Nothing listens on the socket (yet, or any more).
    Connect(io::Error),
    /// The deadline passed.
    Timeout,
    /// The connection broke, or what came is not an HTTP answer Norn accepts; the text says which.
    Broken(String),
}

/// Sends one request and reads its answer, all before `deadline`; a body longer than `max_body` is refused.
pub(crate) fn call(
    socket: &Path,
    method: &str,
    target: &str,
    body: Option<&[u8]>,
    deadline: Instant,
    max_body: usize,
) -> Result<Response, Failure> {
    let stream = UnixStream::connect(socket).map_err(Failure::Connect)?;
    let mut wire = Wire { stream, buffer: vec![], deadline };
    let mut head = format!("{method} {target} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    if let Some(body) = body {
        head.push_str(&format!("Content-Type: application/json\r\nContent-Length: {}\r\n", body.len()));
    }
    head.push_str("\r\n");
    wire.send(head.as_bytes())?;
    if let Some(body) = body {
        wire.send(body)?;
    }

    let status_line = wire.line(MAX_HEAD)?;
    let status = parse_status(&status_line).ok_or_else(|| broken("the answer does not start with an HTTP status"))?;
    let (mut length, mut chunked, mut head_bytes) = (None, false, status_line.len());
    loop {
        let line = wire.line(MAX_HEAD)?;
        head_bytes += line.len() + 2;
        if head_bytes > MAX_HEAD {
            return Err(broken("the answer's headers are too long"));
        }
        if line.is_empty() {
            break;
        }
        let (name, value) = line.split_once(':').ok_or_else(|| broken("a header without a colon"))?;
        let value = value.trim();
        if name.eq_ignore_ascii_case("content-length") {
            length = Some(value.parse::<usize>().map_err(|_| broken("a Content-Length that is not a number"))?);
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            chunked = value.eq_ignore_ascii_case("chunked");
            if !chunked {
                return Err(broken("a transfer encoding other than chunked"));
            }
        }
    }
    let body = if chunked {
        let mut body = vec![];
        loop {
            let line = wire.line(64)?;
            let size = line.split(';').next().unwrap_or("").trim();
            let size = usize::from_str_radix(size, 16).map_err(|_| broken("a chunk size that is not a number"))?;
            if size == 0 {
                break; // what follows (trailers) is not read: the connection is closed after this answer
            }
            if size > max_body - body.len() {
                return Err(broken("the answer is too long"));
            }
            body.extend_from_slice(&wire.exactly(size)?);
            if !wire.line(2)?.is_empty() {
                return Err(broken("a chunk that does not end where it says"));
            }
        }
        body
    } else if let Some(length) = length {
        if length > max_body {
            return Err(broken("the answer is too long"));
        }
        wire.exactly(length)?
    } else {
        wire.until_closed(max_body)?
    };
    Ok(Response { status, body })
}

fn broken(what: &str) -> Failure {
    Failure::Broken(what.to_string())
}

/// The status of "HTTP/1.1 200 OK".
fn parse_status(line: &str) -> Option<u16> {
    let mut parts = line.split(' ');
    let version = parts.next()?;
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return None;
    }
    let code = parts.next()?;
    if code.len() != 3 {
        return None;
    }
    code.parse::<u16>().ok().filter(|c| (200..600).contains(c))
}

/// The connection, what was read from it beyond what was asked for, and the time everything must be done by.
struct Wire {
    stream: UnixStream,
    buffer: Vec<u8>,
    deadline: Instant,
}

impl Wire {
    /// The time left, or a timeout when there is none.
    fn left(&self) -> Result<std::time::Duration, Failure> {
        let left = self.deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(Failure::Timeout);
        }
        Ok(left)
    }

    fn failed(e: io::Error) -> Failure {
        match e.kind() {
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => Failure::Timeout,
            _ => Failure::Broken(format!("the connection broke: {e}")),
        }
    }

    fn send(&mut self, mut bytes: &[u8]) -> Result<(), Failure> {
        while !bytes.is_empty() {
            let left = self.left()?;
            self.stream.set_write_timeout(Some(left)).map_err(Self::failed)?;
            match self.stream.write(bytes) {
                Ok(0) => return Err(broken("the connection closed while the request was sent")),
                Ok(n) => bytes = &bytes[n..],
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(Self::failed(e)),
            }
        }
        Ok(())
    }

    /// Reads more into the buffer; false at the end of the connection.
    fn more(&mut self) -> Result<bool, Failure> {
        let left = self.left()?;
        self.stream.set_read_timeout(Some(left)).map_err(Self::failed)?;
        let mut chunk = [0u8; 16 * 1024];
        loop {
            match self.stream.read(&mut chunk) {
                Ok(0) => return Ok(false),
                Ok(n) => {
                    self.buffer.extend_from_slice(&chunk[..n]);
                    return Ok(true);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(Self::failed(e)),
            }
        }
    }

    /// The next line, without its CR LF; at most `max` bytes.
    fn line(&mut self, max: usize) -> Result<String, Failure> {
        loop {
            if let Some(end) = self.buffer.windows(2).position(|w| w == b"\r\n") {
                if end > max {
                    return Err(broken("a line that is too long"));
                }
                let line: Vec<u8> = self.buffer.drain(..end + 2).take(end).collect();
                return String::from_utf8(line).map_err(|_| broken("a line that is not text"));
            }
            if self.buffer.len() > max + 1 {
                return Err(broken("a line that is too long"));
            }
            if !self.more()? {
                return Err(broken("the connection closed in the middle of the answer"));
            }
        }
    }

    fn exactly(&mut self, n: usize) -> Result<Vec<u8>, Failure> {
        while self.buffer.len() < n {
            if !self.more()? {
                return Err(broken("the connection closed in the middle of the answer"));
            }
        }
        Ok(self.buffer.drain(..n).collect())
    }

    fn until_closed(&mut self, max: usize) -> Result<Vec<u8>, Failure> {
        while self.more()? {
            if self.buffer.len() > max {
                return Err(broken("the answer is too long"));
            }
        }
        Ok(std::mem::take(&mut self.buffer))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixListener;
    use std::path::PathBuf;
    use std::time::Duration;

    /// A folder of its own for one test, removed with it.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Folder {
            let path = std::env::temp_dir().join(format!("norn-http-{}-{name}", std::process::id()));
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

    /// A server that reads one request and sends `answer`, then closes (after `wait`); the request it read comes back.
    fn serve_once(folder: &Folder, answer: &'static [u8], wait: Duration) -> (PathBuf, std::thread::JoinHandle<Vec<u8>>) {
        let socket = folder.0.join("s.sock");
        let listener = UnixListener::bind(&socket).expect("a socket");
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("a connection");
            let mut request = vec![];
            let mut byte = [0u8; 1];
            // the head, then the body its Content-Length names
            while !request.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
                request.push(byte[0]);
            }
            let head = String::from_utf8_lossy(&request).to_lowercase();
            let length: usize =
                head.lines().find_map(|l| l.strip_prefix("content-length: ")).and_then(|v| v.trim().parse().ok()).unwrap_or(0);
            let mut body = vec![0u8; length];
            stream.read_exact(&mut body).expect("the body");
            request.extend_from_slice(&body);
            std::thread::sleep(wait);
            let _ = stream.write_all(answer);
            request
        });
        (socket, handle)
    }

    fn soon() -> Instant {
        Instant::now() + Duration::from_secs(5)
    }

    #[test]
    fn a_request_is_sent_whole_and_the_answer_read_by_its_length() {
        let folder = Folder::new("length");
        let answer = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\ncontent-length: 7\r\n\r\n{\"a\":1}trailing";
        let (socket, server) = serve_once(&folder, answer, Duration::ZERO);
        let got = call(&socket, "POST", "/completion", Some(b"{\"prompt\":\"x\"}"), soon(), 1024).expect("an answer");
        assert_eq!((got.status, got.body.as_slice()), (200, &b"{\"a\":1}"[..]));
        let request = String::from_utf8(server.join().unwrap()).unwrap();
        assert_eq!(
            request,
            "POST /completion HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\n\
             Content-Length: 14\r\n\r\n{\"prompt\":\"x\"}"
        );
    }

    #[test]
    fn a_chunked_answer_and_one_that_ends_with_the_connection_are_read_too() {
        let folder = Folder::new("chunked");
        let answer = b"HTTP/1.1 503 Service Unavailable\r\nTransfer-Encoding: chunked\r\n\r\n4\r\n{\"a\"\r\n3;x=y\r\n:1}\r\n0\r\n\r\n";
        let (socket, server) = serve_once(&folder, answer, Duration::ZERO);
        let got = call(&socket, "GET", "/health", None, soon(), 1024).expect("an answer");
        assert_eq!((got.status, got.body.as_slice()), (503, &b"{\"a\":1}"[..]));
        assert_eq!(server.join().unwrap(), b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");

        let folder = Folder::new("to-end");
        let (socket, server) = serve_once(&folder, b"HTTP/1.0 200 OK\r\n\r\nall of it", Duration::ZERO);
        let got = call(&socket, "GET", "/health", None, soon(), 1024).expect("an answer");
        assert_eq!((got.status, got.body.as_slice()), (200, &b"all of it"[..]));
        server.join().unwrap();
    }

    #[test]
    fn an_answer_that_is_not_http_or_too_long_is_refused() {
        let cases: [(&str, &'static [u8]); 12] = [
            ("garbage", b"hello\r\n\r\n"),
            ("version", b"HTTP/2 200 OK\r\n\r\n"),
            ("status", b"HTTP/1.1 abc OK\r\n\r\n"),
            ("status-range", b"HTTP/1.1 099 OK\r\n\r\n"),
            ("header", b"HTTP/1.1 200 OK\r\nno colon here\r\n\r\n"),
            ("length", b"HTTP/1.1 200 OK\r\nContent-Length: -1\r\n\r\n"),
            ("long", b"HTTP/1.1 200 OK\r\nContent-Length: 1025\r\n\r\n"),
            ("short", b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nfive!"),
            ("encoding", b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\n\r\n"),
            ("chunk-size", b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n"),
            ("chunk-long", b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nfffffff\r\n"),
            ("chunk-end", b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nabc\r\n0\r\n\r\n"),
        ];
        for (name, answer) in cases {
            let folder = Folder::new(name);
            let (socket, server) = serve_once(&folder, answer, Duration::ZERO);
            let got = call(&socket, "GET", "/health", None, soon(), 1024);
            assert!(matches!(got, Err(Failure::Broken(_))), "{name}: {got:?}");
            server.join().unwrap();
        }
        // headers without an end, and a body without a length that never stops, are cut off at the limits
        let folder = Folder::new("head");
        let head: &'static [u8] = Box::leak(format!("HTTP/1.1 200 OK\r\n{}", "X-A: b\r\n".repeat(4_000)).into_bytes().into_boxed_slice());
        let (socket, server) = serve_once(&folder, head, Duration::ZERO);
        assert!(matches!(call(&socket, "GET", "/health", None, soon(), 1024), Err(Failure::Broken(_))));
        server.join().unwrap();
        let folder = Folder::new("endless");
        let body: &'static [u8] = Box::leak(format!("HTTP/1.1 200 OK\r\n\r\n{}", "a".repeat(100_000)).into_bytes().into_boxed_slice());
        let (socket, server) = serve_once(&folder, body, Duration::ZERO);
        assert!(matches!(call(&socket, "GET", "/health", None, soon(), 1024), Err(Failure::Broken(_))));
        server.join().unwrap();
    }

    #[test]
    fn a_server_that_is_slow_or_not_there_is_told_apart() {
        let folder = Folder::new("slow");
        let (socket, server) = serve_once(&folder, b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n", Duration::from_millis(600));
        let started = Instant::now();
        let got = call(&socket, "GET", "/health", None, Instant::now() + Duration::from_millis(100), 1024);
        assert!(matches!(got, Err(Failure::Timeout)), "{got:?}");
        assert!(started.elapsed() < Duration::from_millis(500), "waited {:?}", started.elapsed());
        server.join().unwrap();

        let got = call(&folder.0.join("nobody.sock"), "GET", "/health", None, soon(), 1024);
        assert!(matches!(got, Err(Failure::Connect(_))), "{got:?}");
        // a deadline already past sends nothing
        let folder = Folder::new("past");
        let (socket, server) = serve_once(&folder, b"", Duration::ZERO);
        assert!(matches!(call(&socket, "GET", "/health", None, Instant::now(), 1024), Err(Failure::Timeout)));
        assert_eq!(server.join().unwrap(), b"");
    }
}
