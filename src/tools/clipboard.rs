//! Clipboard text reader (`arboard`).

/// Clipboard text, truncated to the configured maximum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipboardText {
    pub text: String,
    pub total_chars: usize,
    pub truncated: bool,
}

/// Abstraction so the executor can be unit-tested without a desktop session.
pub trait ClipboardReader: Send + Sync {
    /// Blocking read; the executor calls this on the blocking pool.
    fn read_text(&self, max_chars: usize) -> Result<ClipboardText, String>;
}

#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClipboard;

impl ClipboardReader for SystemClipboard {
    fn read_text(&self, max_chars: usize) -> Result<ClipboardText, String> {
        let mut clipboard =
            arboard::Clipboard::new().map_err(|e| format!("clipboard unavailable: {e}"))?;
        let text = match clipboard.get_text() {
            Ok(t) => t,
            Err(arboard::Error::ContentNotAvailable) => String::new(),
            Err(e) => return Err(format!("could not read clipboard text: {e}")),
        };
        Ok(truncate(text, max_chars))
    }
}

pub fn truncate(text: String, max_chars: usize) -> ClipboardText {
    let total_chars = text.chars().count();
    if total_chars <= max_chars {
        return ClipboardText {
            text,
            total_chars,
            truncated: false,
        };
    }
    ClipboardText {
        text: text.chars().take(max_chars).collect(),
        total_chars,
        truncated: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncates_on_char_boundaries() {
        let t = truncate("héllo wörld".to_owned(), 4);
        assert_eq!(t.text, "héll");
        assert!(t.truncated);
        assert_eq!(t.total_chars, 11);
        let t = truncate("ok".to_owned(), 4);
        assert!(!t.truncated);
    }
}
