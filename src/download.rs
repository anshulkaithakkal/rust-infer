//! Fetches GPT-2's files with the computer's own `curl`, and decides where they
//! are kept.
//!
//! A file only gets its real name after its checksum matched. Until then it is
//! called `.part`, which the engine never opens.

use std::ffi::OsString;
use std::fs::{self, File, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};

use crate::sha256;

/// One exact version of the files, so that they cannot change under us.
pub const GPT2_URL: &str =
    "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e";

pub const GPT2_FILES: [RemoteFile; 2] = [
    RemoteFile {
        name: "config.json",
        bytes: 665,
        sha256: "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
    },
    RemoteFile {
        name: "model.safetensors",
        bytes: 548_105_171,
        sha256: "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    },
];

/// A file to fetch, and how to recognise it.
pub struct RemoteFile {
    pub name: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
}

/// The folder to load from when none was given: `models/gpt2` if the current
/// folder has it, otherwise the one that `download` fills.
pub fn find_model() -> Result<PathBuf, String> {
    let local = PathBuf::from("models/gpt2");
    if has_model(&local) {
        return Ok(local);
    }
    let folder = user_folder()?;
    if has_model(&folder) {
        return Ok(folder);
    }
    Err(
        "GPT-2 is not on this computer yet. Get it with `rust-infer download` (548 MB), \
         or point to a copy with --model"
            .into(),
    )
}

fn has_model(folder: &Path) -> bool {
    GPT2_FILES
        .iter()
        .all(|file| folder.join(file.name).is_file())
}

/// Where `download` puts GPT-2, so that every folder can use the same copy.
pub fn user_folder() -> Result<PathBuf, String> {
    cache_folder(cfg!(windows), |name| std::env::var_os(name))
        .map(|cache| cache.join("rust-infer").join("gpt2"))
        .ok_or("cannot find your home folder. Choose a folder with --model".into())
}

/// Takes the system and the variables as arguments to be testable anywhere.
fn cache_folder(windows: bool, variable: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    // A relative path would mean a different folder in every folder.
    let folder = |name| {
        variable(name)
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
    };
    if windows {
        folder("LOCALAPPDATA")
    } else {
        folder("XDG_CACHE_HOME").or_else(|| Some(folder("HOME")?.join(".cache")))
    }
}

/// Makes sure `folder` holds every file, fetching the missing ones from `url`.
///
/// `curl` is the program to run.
pub fn fetch(curl: &str, url: &str, files: &[RemoteFile], folder: &Path) -> Result<(), String> {
    fs::create_dir_all(folder).map_err(|e| format!("cannot create {}: {e}", folder.display()))?;

    // Two downloads writing to the same file would damage it. The lock ends with
    // this process, however it ends.
    let path = folder.join("download.lock");
    let lock = File::create(&path).map_err(|e| format!("cannot create {}: {e}", path.display()))?;
    lock.try_lock().map_err(|e| match e {
        TryLockError::WouldBlock => format!("another download to {} is running", folder.display()),
        TryLockError::Error(e) => format!(
            "cannot lock {}: {e}. Choose another folder with --model",
            path.display()
        ),
    })?;

    for file in files {
        fetch_one(curl, url, file, folder)?;
    }
    Ok(())
}

fn fetch_one(curl: &str, url: &str, file: &RemoteFile, folder: &Path) -> Result<(), String> {
    let path = folder.join(file.name);
    if path.exists() {
        // It may be someone's own model, so it is not ours to replace.
        return match matches(&path, file)? {
            true => Ok(()),
            false => Err(format!(
                "{} is not the original GPT-2 file. Move or delete it, then try again",
                path.display()
            )),
        };
    }

    let part = folder.join(format!("{}.part", file.name));
    let have = fs::metadata(&part).map_or(0, |data| data.len());
    // Asking for the bytes after the last one is an error, so skip a full file.
    if have < file.bytes {
        eprintln!("Downloading {}", file.name);
        let status = append(curl, &format!("{url}/{}", file.name), have, &part)?;
        if !status.success() {
            return Err(format!(
                "the download of {} stopped ({status}). Run the same command again to continue. \
                 To start over, delete {}",
                file.name,
                part.display()
            ));
        }
    }

    if !matches(&part, file)? {
        fs::remove_file(&part).map_err(|e| format!("cannot delete {}: {e}", part.display()))?;
        return Err(format!(
            "{} arrived damaged and was deleted. Run the same command again",
            file.name
        ));
    }
    // Without the sync, a power cut could leave the real name on missing data.
    File::options()
        .write(true)
        .open(&part)
        .and_then(|opened| opened.sync_all())
        .and_then(|()| fs::rename(&part, &path))
        .map_err(|e| format!("cannot create {}: {e}", path.display()))
}

/// Adds everything after the first `have` bytes of `url` to the end of `part`.
///
/// `curl` hands the bytes to us instead of writing the file itself. If it did, it
/// could outlive this process and still be writing after a later download had
/// checked the file. For the same reason it must not retry: it would send the
/// start again, and we would add it twice.
fn append(curl: &str, url: &str, have: u64, part: &Path) -> Result<ExitStatus, String> {
    let cannot_write = |e: io::Error| format!("cannot write {}: {e}", part.display());
    let mut output = File::options()
        .create(true)
        .append(true)
        .open(part)
        .map_err(cannot_write)?;
    let mut child = Command::new(curl)
        .args(["--fail", "--location", "--progress-bar"])
        .args(["--continue-at", &have.to_string()])
        .arg(url)
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot run {curl}, which does the downloading: {e}"))?;
    let copied = match child.stdout.take() {
        // This closes the pipe when it ends, so curl stops if writing failed.
        Some(mut bytes) => io::copy(&mut bytes, &mut output),
        None => Ok(0),
    };
    let status = child.wait();
    copied.map_err(cannot_write)?;
    status.map_err(|e| format!("cannot run {curl}: {e}"))
}

/// Whether the file at `path` has the expected size and checksum.
fn matches(path: &Path, file: &RemoteFile) -> Result<bool, String> {
    let check = || {
        let opened = File::open(path)?;
        // The size is instant to check, the checksum takes seconds.
        Ok(opened.metadata()?.len() == file.bytes && sha256::hex(opened)? == file.sha256)
    };
    check().map_err(|e: io::Error| format!("cannot read {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(windows))]
    #[test]
    fn cache_folder_follows_the_system() {
        let find = |windows, variables: &[(&str, &str)]| {
            cache_folder(windows, |name| {
                let (_, value) = variables.iter().find(|(n, _)| *n == name)?;
                Some(value.into())
            })
        };
        let home = ("HOME", "/home/me");
        assert_eq!(find(false, &[home]), Some("/home/me/.cache".into()));
        assert_eq!(
            find(false, &[home, ("XDG_CACHE_HOME", "/big")]),
            Some("/big".into())
        );
        for ignored in ["", "relative"] {
            assert_eq!(
                find(false, &[home, ("XDG_CACHE_HOME", ignored)]),
                Some("/home/me/.cache".into())
            );
        }
        assert_eq!(find(false, &[]), None);
        assert_eq!(
            find(true, &[home, ("LOCALAPPDATA", "/local")]),
            Some("/local".into())
        );
        assert_eq!(find(true, &[home]), None);
    }
}
