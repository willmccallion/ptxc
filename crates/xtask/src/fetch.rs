//! `cargo xtask fetch onnx-tests | imagenetv2 | wikitext2 | sst2`: downloads
//! a pinned file, checks its SHA-256, and places it under `data/`: one
//! directory of the ONNX release's archive into `data/onnx/<tag>/node/`,
//! one of ImageNetV2's into `data/datasets/imagenetv2/`, WikiText-2's test
//! split as `data/datasets/wikitext-2/test.parquet` and its training split as
//! `data/datasets/wikitext-2-train/train.parquet`, and SST-2's validation
//! and training splits as `data/datasets/sst2-<split>/<split>.parquet`.

mod download;
mod extract;
#[cfg(test)]
mod test_archive;

use crate::pin::{
    Contents, IMAGENET_V2, ONNX_SDIST, ONNX_TAG, PinnedDownload, SST2_TRAIN, SST2_VALIDATION,
    WIKITEXT_2_TEST, WIKITEXT_2_TRAIN,
};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// A failure to fetch pinned test data.
#[derive(Debug, Error)]
pub(crate) enum FetchError {
    #[error("downloading {url}: {source}")]
    Download { url: &'static str, source: Box<ureq::Error> },
    #[error("{url} has SHA-256 {actual}, but {expected} is pinned")]
    Checksum { url: &'static str, expected: &'static str, actual: String },
    #[error("reading the archive: {0}")]
    ReadArchive(std::io::Error),
    #[error("writing {}: {source}", .path.display())]
    Write { path: PathBuf, source: std::io::Error },
    #[error("archive entry {} leaves its directory", .0.display())]
    UnsafePath(PathBuf),
    #[error("archive entry {} is a {kind}, not a file or directory", .path.display())]
    UnsupportedEntry { path: PathBuf, kind: String },
    #[error("the archive has no files under {prefix}")]
    NothingUnderPrefix { prefix: &'static str },
}

/// Fetches the node tests of the pinned ONNX release, unless they are
/// already in place.
pub(crate) fn onnx_tests(workspace: &Path) -> Result<(), FetchError> {
    let relative = Path::new("data/onnx").join(ONNX_TAG).join("node");
    fetch(workspace, &ONNX_SDIST, &relative, &format!("the ONNX {ONNX_TAG} node tests"))
}

/// Fetches ImageNetV2's matched-frequency images, unless they are already in
/// place.
pub(crate) fn imagenet_v2(workspace: &Path) -> Result<(), FetchError> {
    fetch(workspace, &IMAGENET_V2, Path::new("data/datasets/imagenetv2"), "ImageNetV2")
}

/// Fetches WikiText-2's raw test and training splits, each unless it is
/// already in place.
pub(crate) fn wikitext_2(workspace: &Path) -> Result<(), FetchError> {
    let test = Path::new("data/datasets/wikitext-2");
    fetch(workspace, &WIKITEXT_2_TEST, test, "WikiText-2's test split")?;
    let train = Path::new("data/datasets/wikitext-2-train");
    fetch(workspace, &WIKITEXT_2_TRAIN, train, "WikiText-2's training split")
}

/// Fetches GLUE's SST-2 validation and training splits, each unless it is
/// already in place.
pub(crate) fn sst2(workspace: &Path) -> Result<(), FetchError> {
    let validation = Path::new("data/datasets/sst2-validation");
    fetch(workspace, &SST2_VALIDATION, validation, "SST-2's validation split")?;
    fetch(workspace, &SST2_TRAIN, Path::new("data/datasets/sst2-train"), "SST-2's training split")
}

/// Downloads `pin`, checks it, and places what it keeps in
/// `workspace/relative`, unless that directory already exists.
fn fetch(
    workspace: &Path,
    pin: &PinnedDownload,
    relative: &Path,
    what: &str,
) -> Result<(), FetchError> {
    let destination = workspace.join(relative);
    if destination.is_dir() {
        eprintln!("{} already holds {what}", relative.display());
        return Ok(());
    }
    eprintln!("downloading {}", pin.url);
    let downloaded = download::download(pin.url, pin.size)
        .map_err(|source| FetchError::Download { url: pin.url, source: Box::new(source) })?;
    verify_checksum(&downloaded, pin)?;
    place_atomically(&downloaded, pin, &destination)?;
    eprintln!("placed {what} in {}", relative.display());
    Ok(())
}

/// Checks `downloaded` against the pinned SHA-256.
fn verify_checksum(downloaded: &[u8], pin: &PinnedDownload) -> Result<(), FetchError> {
    let actual = download::sha256_hex(downloaded);
    if actual != pin.sha256 {
        return Err(FetchError::Checksum { url: pin.url, expected: pin.sha256, actual });
    }
    Ok(())
}

/// Places what `pin` keeps of `downloaded` in a staging directory beside
/// `destination` and renames it into place, so an interrupted fetch never
/// leaves a partial `destination`.
fn place_atomically(
    downloaded: &[u8],
    pin: &PinnedDownload,
    destination: &Path,
) -> Result<(), FetchError> {
    let staging = destination.with_extension("partial");
    let write_error = |path: &Path| {
        let path = path.to_owned();
        move |source| FetchError::Write { path, source }
    };
    if staging.exists() {
        std::fs::remove_dir_all(&staging).map_err(write_error(&staging))?;
    }
    match pin.contents {
        Contents::Archive { packing, prefix } => {
            extract::extract_prefix(downloaded, packing, prefix, &staging)?;
        }
        Contents::File { name } => {
            std::fs::create_dir_all(&staging).map_err(write_error(&staging))?;
            let file = staging.join(name);
            std::fs::write(&file, downloaded).map_err(write_error(&file))?;
        }
    }
    std::fs::rename(&staging, destination).map_err(write_error(destination))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PIN: PinnedDownload = PinnedDownload {
        url: "https://example.invalid/archive.tar.gz",
        // SHA-256 of "abc", from FIPS 180-2.
        sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        size: crate::pin::DownloadSize(3),
        contents: Contents::Archive { packing: crate::pin::Packing::TarGz, prefix: "pkg/node" },
    };

    #[test]
    fn matching_archive_passes_the_checksum() {
        assert!(verify_checksum(b"abc", &PIN).is_ok());
    }

    #[test]
    fn changed_archive_fails_the_checksum_with_both_digests() {
        let error = verify_checksum(b"abd", &PIN).unwrap_err();

        let FetchError::Checksum { expected, actual, .. } = error else { panic!("{error}") };
        assert_eq!(expected, PIN.sha256);
        assert_eq!(actual, download::sha256_hex(b"abd"));
        assert_ne!(actual, expected);
    }

    #[test]
    fn unpacking_creates_the_destination_with_the_files() {
        let workspace = tempfile::tempdir().unwrap();
        let destination = workspace.path().join("node");
        let archive = test_archive::tarball(&[("pkg/node/test_abs/model.onnx", "model")]);

        place_atomically(&archive, &PIN, &destination).unwrap();

        let model = std::fs::read_to_string(destination.join("test_abs/model.onnx")).unwrap();
        assert_eq!(model, "model");
        assert!(!destination.with_extension("partial").exists());
    }

    #[test]
    fn unpacking_replaces_a_leftover_staging_directory() {
        let workspace = tempfile::tempdir().unwrap();
        let destination = workspace.path().join("node");
        let staging = destination.with_extension("partial");
        std::fs::create_dir(&staging).unwrap();
        std::fs::write(staging.join("leftover"), "stale").unwrap();
        let archive = test_archive::tarball(&[("pkg/node/test_abs/model.onnx", "model")]);

        place_atomically(&archive, &PIN, &destination).unwrap();

        assert!(destination.join("test_abs/model.onnx").exists());
        assert!(!destination.join("leftover").exists());
    }

    #[test]
    fn a_single_file_is_placed_under_its_name() {
        let workspace = tempfile::tempdir().unwrap();
        let destination = workspace.path().join("wikitext-2");
        let pin = PinnedDownload { contents: Contents::File { name: "test.parquet" }, ..PIN };

        place_atomically(b"abc", &pin, &destination).unwrap();

        assert_eq!(std::fs::read(destination.join("test.parquet")).unwrap(), b"abc");
        assert!(!destination.with_extension("partial").exists());
    }

    #[test]
    fn a_failed_unpack_leaves_no_destination() {
        let workspace = tempfile::tempdir().unwrap();
        let destination = workspace.path().join("node");
        let archive = test_archive::tarball(&[("pkg/other/file", "x")]);

        let error = place_atomically(&archive, &PIN, &destination).unwrap_err();

        assert!(matches!(error, FetchError::NothingUnderPrefix { .. }), "{error}");
        assert!(!destination.exists());
    }

    #[test]
    fn pinned_digests_are_lowercase_sha256_hex() {
        for digest in
            [ONNX_SDIST, IMAGENET_V2, WIKITEXT_2_TEST, WIKITEXT_2_TRAIN].map(|pin| pin.sha256)
        {
            assert_eq!(digest.len(), 64);
            assert!(digest.chars().all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c)));
        }
    }
}
