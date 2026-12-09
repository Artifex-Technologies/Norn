//! The caller's side of the service's socket, for `norn ask` and `norn bench`: one request line sent, one answer line
//! read. Other programs speak the same few lines themselves (docs/CONTRACTS.md); this is not a library for them.
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::Json;

/// The longest answer line read: far more than the largest request can be answered with.
const MAX_ANSWER: usize = 1024 * 1024;

/// Sends the request to the service on `socket`, as one line with its keys in the order written, and returns the
/// answer line (an answer or an error object), waiting at most `patience` for it.
pub fn ask(socket: &Path, request: &Json, patience: Duration) -> Result<Value, String> {
    let failed = |e: std::io::Error| format!("{}: {e}", socket.display());
    let mut stream = UnixStream::connect(socket).map_err(|e| {
        format!(
            "nothing answers on {} ({e}): start `norn serve`, or let systemd start it (`systemctl --user enable --now \
             norn.socket`)",
            socket.display()
        )
    })?;
    let deadline = Instant::now() + patience;
    stream.set_write_timeout(Some(patience)).map_err(failed)?;
    stream.write_all(format!("{request}\n").as_bytes()).map_err(failed)?;
    let mut line: Vec<u8> = vec![];
    let mut chunk = [0u8; 16 * 1024];
    while !line.contains(&b'\n') {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(format!("no answer on {} in {} s", socket.display(), patience.as_secs_f64()));
        }
        stream.set_read_timeout(Some(left)).map_err(failed)?;
        match stream.read(&mut chunk) {
            Ok(0) => return Err(format!("{} closed without an answer", socket.display())),
            Ok(n) => line.extend_from_slice(&chunk[..n]),
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {}
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(failed(e)),
        }
        if line.len() > MAX_ANSWER {
            return Err(format!("the answer on {} is too long", socket.display()));
        }
    }
    let end = line.iter().position(|b| *b == b'\n').unwrap_or(line.len());
    serde_json::from_slice(&line[..end]).map_err(|_| format!("the answer on {} is not JSON", socket.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixListener;

    /// A service that reads one line and sends `answer` (after `wait`); the line it read comes back.
    fn once(name: &str, answer: &'static [u8], wait: Duration) -> (std::path::PathBuf, std::thread::JoinHandle<String>) {
        let folder = std::env::temp_dir().join(format!("norn-client-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        let socket = folder.join("norn.sock");
        let listener = UnixListener::bind(&socket).unwrap();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let (mut line, mut byte) = (vec![], [0u8; 1]);
            while !line.ends_with(b"\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
                line.push(byte[0]);
            }
            std::thread::sleep(wait);
            let _ = stream.write_all(answer);
            let _ = std::fs::remove_dir_all(&folder);
            String::from_utf8(line).unwrap()
        });
        (socket, handle)
    }

    #[test]
    fn a_request_goes_out_as_one_line_and_the_answer_line_comes_back() {
        let (socket, service) = once("line", b"{\"answers\": {}}\nmore", Duration::ZERO);
        // written over several lines, and not in the order of its keys: sent as one line, in the order written
        let request =
            Json::parse(b"{\"state\": \"two\\nlines\",\n \"questions\": {\"q\": {\"criteria\": {\"b\": 1, \"a\": 2}}}}\n").unwrap();
        let got = ask(&socket, &request, Duration::from_secs(5)).expect("an answer");
        assert_eq!(got, serde_json::json!({"answers": {}}));
        assert_eq!(service.join().unwrap(), "{\"state\":\"two\\nlines\",\"questions\":{\"q\":{\"criteria\":{\"b\":1,\"a\":2}}}}\n");
    }

    #[test]
    fn no_service_a_slow_one_and_a_wrong_answer_are_errors_that_say_so() {
        let request = Json::Object(vec![]);
        let nobody = std::env::temp_dir().join(format!("norn-client-{}-nobody.sock", std::process::id()));
        assert!(ask(&nobody, &request, Duration::from_secs(1)).unwrap_err().contains("nothing answers on"));

        let (socket, service) = once("slow", b"{}\n", Duration::from_millis(600));
        let asked = Instant::now();
        assert!(ask(&socket, &request, Duration::from_millis(100)).unwrap_err().contains("no answer on"));
        assert!(asked.elapsed() < Duration::from_millis(500));
        service.join().unwrap();

        let (socket, service) = once("closed", b"", Duration::ZERO);
        assert!(ask(&socket, &request, Duration::from_secs(5)).unwrap_err().ends_with("closed without an answer"));
        service.join().unwrap();
        let (socket, service) = once("text", b"hello\n", Duration::ZERO);
        assert!(ask(&socket, &request, Duration::from_secs(5)).unwrap_err().ends_with("is not JSON"));
        service.join().unwrap();
    }
}
