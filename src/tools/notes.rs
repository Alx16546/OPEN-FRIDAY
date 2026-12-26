//! Local notes & reminders persisted to `data/notes.json` with atomic writes.

use std::path::{Path, PathBuf};

use chrono::{DateTime, Local, NaiveDateTime, TimeZone, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::Mutex;

use crate::storage::{self, StorageError};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Note {
    pub id: u64,
    pub text: String,
    pub created_at: DateTime<Utc>,
    #[serde(default)]
    pub remind_at: Option<DateTime<Utc>>,
    /// Set once the reminder has been surfaced so it fires only once.
    #[serde(default)]
    pub notified: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct NotesFile {
    next_id: u64,
    notes: Vec<Note>,
}

#[derive(Debug, Error)]
pub enum NotesError {
    #[error(transparent)]
    Storage(#[from] StorageError),
    #[error("note #{0} does not exist")]
    NotFound(u64),
    #[error("could not understand reminder time '{0}' (use RFC 3339 or 'YYYY-MM-DD HH:MM')")]
    BadTime(String),
    #[error("reminder time {0} is in the past")]
    PastTime(String),
    #[error("note storage task failed: {0}")]
    Join(String),
}

/// Thread-safe notes store. All file I/O runs on the blocking pool; a mutex serialises
/// read-modify-write cycles so concurrent tool calls cannot lose updates.
pub struct NotesStore {
    path: PathBuf,
    lock: Mutex<()>,
}

impl NotesStore {
    pub fn new(data_dir: &Path) -> Self {
        Self {
            path: data_dir.join("notes.json"),
            lock: Mutex::new(()),
        }
    }

    async fn with_file<R: Send + 'static>(
        &self,
        mutate: impl FnOnce(&mut NotesFile) -> Result<(R, bool), NotesError> + Send + 'static,
    ) -> Result<R, NotesError> {
        let _guard = self.lock.lock().await;
        let path = self.path.clone();
        tokio::task::spawn_blocking(move || {
            let mut file: NotesFile = storage::read_json(&path)?;
            let (result, dirty) = mutate(&mut file)?;
            if dirty {
                storage::write_json(&path, &file)?;
            }
            Ok(result)
        })
        .await
        .map_err(|e| NotesError::Join(e.to_string()))?
    }

    pub async fn create(&self, text: String, remind_at: Option<DateTime<Utc>>) -> Result<Note, NotesError> {
        self.with_file(move |file| {
            let max_existing = file.notes.iter().map(|n| n.id).max().unwrap_or(0);
            let id = file.next_id.max(max_existing).saturating_add(1);
            file.next_id = id;
            let note = Note {
                id,
                text: text.trim().to_owned(),
                created_at: Utc::now(),
                remind_at,
                notified: false,
            };
            file.notes.push(note.clone());
            Ok((note, true))
        })
        .await
    }

    pub async fn list(&self) -> Result<Vec<Note>, NotesError> {
        self.with_file(|file| Ok((file.notes.clone(), false))).await
    }

    pub async fn delete(&self, id: u64) -> Result<Note, NotesError> {
        self.with_file(move |file| {
            let idx = file
                .notes
                .iter()
                .position(|n| n.id == id)
                .ok_or(NotesError::NotFound(id))?;
            Ok((file.notes.remove(idx), true))
        })
        .await
    }

    /// Return reminders that are due at `now` and mark them as notified.
    pub async fn take_due(&self, now: DateTime<Utc>) -> Result<Vec<Note>, NotesError> {
        self.with_file(move |file| {
            let mut due = Vec::new();
            for note in &mut file.notes {
                if !note.notified && note.remind_at.is_some_and(|t| t <= now) {
                    note.notified = true;
                    due.push(note.clone());
                }
            }
            let dirty = !due.is_empty();
            Ok((due, dirty))
        })
        .await
    }
}

/// Parse a reminder time: RFC 3339 (`2030-01-01T09:00:00Z`) or local `YYYY-MM-DD HH:MM[:SS]`
/// / `YYYY-MM-DDTHH:MM`. Rejects times more than a minute in the past.
pub fn parse_remind_at(raw: &str, now: DateTime<Utc>) -> Result<DateTime<Utc>, NotesError> {
    let s = raw.trim();
    let parsed = if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        dt.with_timezone(&Utc)
    } else {
        let naive = ["%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%dT%H:%M:%S"]
            .iter()
            .find_map(|fmt| NaiveDateTime::parse_from_str(s, fmt).ok())
            .ok_or_else(|| NotesError::BadTime(s.to_owned()))?;
        Local
            .from_local_datetime(&naive)
            .earliest()
            .ok_or_else(|| NotesError::BadTime(s.to_owned()))?
            .with_timezone(&Utc)
    };
    if parsed < now - chrono::Duration::minutes(1) {
        return Err(NotesError::PastTime(s.to_owned()));
    }
    Ok(parsed)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn create_list_delete() {
        let dir = tempfile::tempdir().unwrap();
        let store = NotesStore::new(dir.path());
        let a = store.create("first".into(), None).await.unwrap();
        let b = store.create("second".into(), None).await.unwrap();
        assert_eq!((a.id, b.id), (1, 2));
        assert_eq!(store.list().await.unwrap().len(), 2);
        store.delete(1).await.unwrap();
        let rest = store.list().await.unwrap();
        assert_eq!(rest.len(), 1);
        assert_eq!(rest[0].text, "second");
        assert!(matches!(store.delete(1).await, Err(NotesError::NotFound(1))));
        // ids are never reused
        let c = store.create("third".into(), None).await.unwrap();
        assert_eq!(c.id, 3);
    }

    #[tokio::test]
    async fn due_reminders_fire_once() {
        let dir = tempfile::tempdir().unwrap();
        let store = NotesStore::new(dir.path());
        let now = Utc::now();
        store
            .create("soon".into(), Some(now + chrono::Duration::seconds(1)))
            .await
            .unwrap();
        store.create("plain".into(), None).await.unwrap();
        assert!(store.take_due(now).await.unwrap().is_empty());
        let later = now + chrono::Duration::seconds(5);
        assert_eq!(store.take_due(later).await.unwrap().len(), 1);
        assert!(store.take_due(later).await.unwrap().is_empty());
    }

    #[test]
    fn parses_reminder_times() {
        let now = Utc.with_ymd_and_hms(2030, 1, 1, 0, 0, 0).unwrap();
        let t = parse_remind_at("2030-01-02T10:00:00Z", now).unwrap();
        assert_eq!(t, Utc.with_ymd_and_hms(2030, 1, 2, 10, 0, 0).unwrap());
        assert!(parse_remind_at("2030-01-05 08:30", now).is_ok());
        assert!(matches!(parse_remind_at("tomorrow-ish", now), Err(NotesError::BadTime(_))));
        assert!(matches!(
            parse_remind_at("2020-01-01T00:00:00Z", now),
            Err(NotesError::PastTime(_))
        ));
    }
}
