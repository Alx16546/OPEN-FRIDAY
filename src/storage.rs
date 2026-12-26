//! Crash-safe persistence helpers: atomic JSON writes and tolerant loads.

use std::io::Write;
use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;
use serde::Serialize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("I/O error on '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to serialise data for '{path}': {source}")]
    Serialize {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("corrupt JSON in '{path}': {source}")]
    Corrupt {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
}

/// Write `bytes` to `path` atomically: write a temp file in the same directory, fsync it,
/// then rename over the destination (`MoveFileExW(MOVEFILE_REPLACE_EXISTING)` on Windows).
/// Readers therefore see either the old or the new file, never a torn write.
pub fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), StorageError> {
    let io_err = |source| StorageError::Io {
        path: path.to_path_buf(),
        source,
    };
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    std::fs::create_dir_all(&parent).map_err(io_err)?;
    let mut tmp = tempfile::NamedTempFile::new_in(&parent).map_err(io_err)?;
    tmp.write_all(bytes).map_err(io_err)?;
    tmp.as_file().sync_all().map_err(io_err)?;
    tmp.persist(path).map_err(|e| io_err(e.error))?;
    Ok(())
}

/// Serialise `value` as pretty JSON and write it atomically.
pub fn write_json<T: Serialize + ?Sized>(path: &Path, value: &T) -> Result<(), StorageError> {
    let bytes = serde_json::to_vec_pretty(value).map_err(|source| StorageError::Serialize {
        path: path.to_path_buf(),
        source,
    })?;
    atomic_write(path, &bytes)
}

/// Read JSON; a missing file yields `T::default()`.
pub fn read_json<T: DeserializeOwned + Default>(path: &Path) -> Result<T, StorageError> {
    match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(|source| StorageError::Corrupt {
            path: path.to_path_buf(),
            source,
        }),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(T::default()),
        Err(source) => Err(StorageError::Io {
            path: path.to_path_buf(),
            source,
        }),
    }
}

/// Like [`read_json`], but a corrupt file is moved aside (`<name>.corrupt-<unix>`) and defaults
/// are returned together with a human-readable warning, so one bad file never bricks startup.
pub fn read_json_or_quarantine<T: DeserializeOwned + Default>(
    path: &Path,
) -> Result<(T, Option<String>), StorageError> {
    match read_json(path) {
        Ok(v) => Ok((v, None)),
        Err(StorageError::Corrupt { source, .. }) => {
            let stamp = chrono::Utc::now().timestamp();
            let mut backup = path.as_os_str().to_owned();
            backup.push(format!(".corrupt-{stamp}"));
            let backup = PathBuf::from(backup);
            std::fs::rename(path, &backup).map_err(|e| StorageError::Io {
                path: path.to_path_buf(),
                source: e,
            })?;
            Ok((
                T::default(),
                Some(format!(
                    "'{}' was corrupt ({source}); moved to '{}' and started fresh",
                    path.display(),
                    backup.display()
                )),
            ))
        }
        Err(e) => Err(e),
    }
}

/// Remove a file, treating "already gone" as success.
pub fn remove_file_if_exists(path: &Path) -> Result<(), StorageError> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(StorageError::Io {
            path: path.to_path_buf(),
            source,
        }),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_overwrite() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("v.json");
        write_json(&path, &vec![1, 2, 3]).unwrap();
        write_json(&path, &vec![4]).unwrap();
        let v: Vec<i32> = read_json(&path).unwrap();
        assert_eq!(v, vec![4]);
    }

    #[test]
    fn missing_file_is_default() {
        let dir = tempfile::tempdir().unwrap();
        let v: Vec<i32> = read_json(&dir.path().join("none.json")).unwrap();
        assert!(v.is_empty());
    }

    #[test]
    fn corrupt_file_is_quarantined() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("h.json");
        std::fs::write(&path, b"{oops").unwrap();
        let (v, warning): (Vec<i32>, _) = read_json_or_quarantine(&path).unwrap();
        assert!(v.is_empty());
        assert!(warning.is_some());
        assert!(!path.exists());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}
