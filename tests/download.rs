//! Downloads from local `file://` addresses, so no test needs the internet.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use rust_infer::download::{RemoteFile, fetch};

const NAME: &str = "model.bin";
const GOOD: &[u8] = b"0123456789";
const FILES: [RemoteFile; 1] = [RemoteFile {
    name: NAME,
    bytes: 10,
    sha256: "84d89877f0d4041efb6bf91a16f0248f2fd573e6af05c19f96bedb9f882f7882",
}];

/// A new folder with a server folder inside, which offers `served` as the file.
struct Setup {
    root: PathBuf,
}

impl Setup {
    fn new(test: &str, served: &[u8]) -> Self {
        let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("download-{test}"));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("server")).unwrap();
        fs::create_dir_all(root.join("models")).unwrap();
        fs::write(root.join("server").join(NAME), served).unwrap();
        Self { root }
    }

    fn file(&self) -> PathBuf {
        self.root.join("models").join(NAME)
    }

    fn part(&self) -> PathBuf {
        self.root.join("models").join(format!("{NAME}.part"))
    }

    fn fetch(&self) -> Result<(), String> {
        self.fetch_with("curl")
    }

    fn fetch_with(&self, curl: &str) -> Result<(), String> {
        let server = self.root.join("server").display().to_string();
        // Windows paths look like C:\a b, addresses like /C:/a%20b.
        let server = server.replace('\\', "/").replace(' ', "%20");
        let url = format!("file:///{}", server.trim_start_matches('/'));
        fetch(curl, &url, &FILES, &self.root.join("models"))
    }
}

#[test]
fn a_good_file_gets_its_real_name() {
    let setup = Setup::new("good", GOOD);
    setup.fetch().unwrap();
    assert_eq!(fs::read(setup.file()).unwrap(), GOOD);
    assert!(!setup.part().exists());
}

#[test]
fn an_interrupted_download_continues() {
    // The server's first half is wrong, so this only works if just the second
    // half is fetched.
    let setup = Setup::new("interrupted", b"xxxxx56789");
    fs::write(setup.part(), &GOOD[..5]).unwrap();
    setup.fetch().unwrap();
    assert_eq!(fs::read(setup.file()).unwrap(), GOOD);
}

#[test]
fn a_complete_part_is_not_fetched_again() {
    let setup = Setup::new("complete", b"");
    fs::write(setup.part(), GOOD).unwrap();
    setup.fetch_with("no-such-program").unwrap();
    assert_eq!(fs::read(setup.file()).unwrap(), GOOD);
}

#[test]
fn a_damaged_file_is_deleted() {
    for (test, served) in [
        ("changed", b"012345678x".as_slice()),
        ("short", b"01234"),
        ("long", b"0123456789x"),
    ] {
        let setup = Setup::new(test, served);
        let error = setup.fetch().unwrap_err();
        assert!(error.contains("damaged"), "{error}");
        assert!(!setup.file().exists());
        assert!(!setup.part().exists());
    }
}

#[test]
fn a_failed_download_keeps_what_arrived() {
    let setup = Setup::new("failed", GOOD);
    fs::remove_file(setup.root.join("server").join(NAME)).unwrap();
    fs::write(setup.part(), &GOOD[..5]).unwrap();
    let error = setup.fetch().unwrap_err();
    assert!(error.contains("again to continue"), "{error}");
    assert!(!setup.file().exists());
    assert_eq!(fs::read(setup.part()).unwrap(), &GOOD[..5]);
}

#[test]
fn a_finished_download_is_kept() {
    let setup = Setup::new("finished", b"");
    fs::write(setup.file(), GOOD).unwrap();
    setup.fetch_with("no-such-program").unwrap();
    assert_eq!(fs::read(setup.file()).unwrap(), GOOD);
}

#[test]
fn a_different_model_is_not_overwritten() {
    let setup = Setup::new("different", GOOD);
    fs::write(setup.file(), "my model").unwrap();
    let error = setup.fetch().unwrap_err();
    assert!(error.contains("not the original"), "{error}");
    assert_eq!(fs::read(setup.file()).unwrap(), b"my model");
}

#[test]
fn a_missing_curl_is_explained() {
    let setup = Setup::new("no-curl", GOOD);
    let error = setup.fetch_with("no-such-program").unwrap_err();
    assert!(error.contains("cannot run no-such-program"), "{error}");
}

#[test]
fn two_downloads_to_one_folder_are_refused() {
    let setup = Setup::new("locked", GOOD);
    let lock = fs::File::create(setup.root.join("models/download.lock")).unwrap();
    lock.lock().unwrap();
    let error = setup.fetch().unwrap_err();
    assert!(error.contains("another download"), "{error}");
    // Dropping it is not enough: another test may be starting curl right now, and
    // that process holds a copy of the lock until curl runs.
    lock.unlock().unwrap();
    setup.fetch().unwrap();
}

/// `generate` looks in the current folder, then in the user's, then gives up.
#[test]
fn generate_finds_the_model_from_any_folder() {
    let setup = Setup::new("find", b"");
    let generate = || {
        let output = Command::new(env!("CARGO_BIN_EXE_rust-infer"))
            .args(["generate", "--prompt", "Hi", "--n", "1"])
            .current_dir(&setup.root)
            .env("XDG_CACHE_HOME", setup.root.join("cache"))
            .env("LOCALAPPDATA", setup.root.join("cache"))
            .output()
            .unwrap();
        assert!(!output.status.success());
        String::from_utf8(output.stderr).unwrap()
    };
    // These are not real models. The error names the folder that was opened.
    let put_model = |folder: &Path| {
        fs::create_dir_all(folder).unwrap();
        fs::write(folder.join("config.json"), "{}").unwrap();
        fs::write(folder.join("model.safetensors"), "").unwrap();
    };

    let error = generate();
    assert!(error.contains("rust-infer download"), "{error}");

    let user = setup.root.join("cache").join("rust-infer").join("gpt2");
    put_model(&user);
    let error = generate();
    assert!(error.contains(user.to_str().unwrap()), "{error}");

    put_model(&setup.root.join("models/gpt2"));
    let error = generate();
    assert!(
        error.contains("cannot load the model in models/gpt2"),
        "{error}"
    );
}
