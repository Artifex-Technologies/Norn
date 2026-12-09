//! Where Norn's things are: its folder under the runtime folder (the service's socket and the model server's private
//! socket), and the model file. The paths other programs rely on are in docs/CONTRACTS.md; change them there too.
use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};

/// The model's file name.
pub const MODEL_FILE: &str = "jevos-v4-q8_0.gguf";
/// Where the model is published.
pub const MODEL_URL: &str = "https://huggingface.co/feder-cr/jev/resolve/main/jevos-v4-q8_0.gguf";
/// The published file's size, in bytes.
pub const MODEL_BYTES: u64 = 942_872_288;
/// The published file's SHA-256, as its publisher lists it: SHA256SUMS.txt of the release below and the file listing
/// at the model's address agree on it.
pub const MODEL_SHA256: &str = "7fbb74c20533447d9d01a6642315badf112229551eb48192ff7047e64e5cc76c";
/// The publisher's release, with its list of checksums.
pub const MODEL_CHECKSUMS: &str = "https://github.com/feder-cr/jev/releases/tag/jevos-v4";

/// The longest path a Unix socket may have here (the kernel's limit is 108 bytes with the final zero).
const MAX_SOCKET_PATH: usize = 100;

/// Norn's folder under the runtime folder: `$XDG_RUNTIME_DIR/norn`.
pub fn runtime_dir() -> Result<PathBuf, String> {
    match std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from) {
        Some(dir) if dir.is_absolute() => Ok(dir.join("norn")),
        _ => Err("XDG_RUNTIME_DIR is not set (it is in a login session and under systemd's user units)".to_string()),
    }
}

/// The service's socket: `$XDG_RUNTIME_DIR/norn/norn.sock`.
pub fn socket() -> Result<PathBuf, String> {
    Ok(runtime_dir()?.join("norn.sock"))
}

/// The model: `$NORN_MODEL`, else `~/.local/share/norn/models/jevos-v4-q8_0.gguf`.
pub fn model() -> Result<PathBuf, String> {
    if let Some(path) = std::env::var_os("NORN_MODEL").filter(|p| !p.is_empty()) {
        return Ok(PathBuf::from(path));
    }
    match std::env::var_os("HOME").map(PathBuf::from) {
        Some(home) if home.is_absolute() => Ok(home.join(".local/share/norn/models").join(MODEL_FILE)),
        _ => Err("HOME is not set: name the model with NORN_MODEL".to_string()),
    }
}

/// Refuses a socket path the kernel would cut short.
pub(crate) fn fits_a_socket(path: &Path) -> Result<(), String> {
    if path.as_os_str().len() > MAX_SOCKET_PATH {
        return Err(format!("{} is too long for a socket's path ({MAX_SOCKET_PATH} bytes at most)", path.display()));
    }
    Ok(())
}

/// A folder only this account can enter: made with mode 0700 when it is missing; an existing one must be a real folder
/// (no link) of this account, and loses any access it gives to others.
pub(crate) fn private_dir(path: &Path) -> Result<(), String> {
    let failed = |e: std::io::Error| format!("{}: {e}", path.display());
    match std::fs::DirBuilder::new().recursive(false).mode(0o700).create(path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(failed(e)),
    }
    let meta = std::fs::symlink_metadata(path).map_err(failed)?;
    // SAFETY: geteuid has no arguments, cannot fail and touches no memory.
    let me = unsafe { libc::geteuid() };
    if !meta.is_dir() || meta.uid() != me {
        return Err(format!("{} is not a folder of this account", path.display()));
    }
    if meta.mode() & 0o077 != 0 {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700)).map_err(failed)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_private_folder_is_made_closed_and_an_open_one_is_closed() {
        let base = std::env::temp_dir().join(format!("norn-paths-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let mode = |p: &Path| std::fs::symlink_metadata(p).unwrap().mode() & 0o777;

        let made = base.join("made");
        private_dir(&made).expect("made");
        assert_eq!(mode(&made), 0o700);
        private_dir(&made).expect("kept");

        let open = base.join("open");
        std::fs::create_dir(&open).unwrap();
        std::fs::set_permissions(&open, std::fs::Permissions::from_mode(0o777)).unwrap();
        private_dir(&open).expect("closed");
        assert_eq!(mode(&open), 0o700);

        // a link to a folder is not a folder of Norn's, and neither is a file; a missing parent is not made
        let link = base.join("link");
        std::os::unix::fs::symlink(&made, &link).unwrap();
        assert!(private_dir(&link).is_err());
        let file = base.join("file");
        std::fs::write(&file, b"").unwrap();
        assert!(private_dir(&file).is_err());
        assert!(private_dir(&base.join("no/such")).is_err());
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn a_socket_path_the_kernel_would_cut_is_refused() {
        assert!(fits_a_socket(Path::new("/run/user/1000/norn/norn.sock")).is_ok());
        assert!(fits_a_socket(&Path::new("/tmp").join("a".repeat(120))).is_err());
    }
}
