//! Modular text-to-speech (TTS) engines.
//!
//! On Windows, `tts::Tts` is `!Send` (backed by `Rc`), so [`WindowsNativeTts`] confines it
//! to a dedicated single-threaded OS worker receiving commands over a bounded channel.

use std::sync::Arc;

use crate::config::VoiceConfig;
use crate::voice::VoiceError;

#[cfg_attr(not(any(all(windows, feature = "voice-native"), test)), allow(dead_code))]
const MAX_SPEECH_CHARS: usize = 600;

pub trait TtsEngine: Send + Sync {
    #[allow(dead_code)]
    fn label(&self) -> &str;
    fn speak(&self, text: &str) -> Result<(), VoiceError>;
    fn stop(&self);
}

/// Strip markdown formatting, inline code markers, and fenced code blocks before speech output.
#[cfg_attr(not(any(all(windows, feature = "voice-native"), test)), allow(dead_code))]
pub fn sanitize_for_speech(text: &str) -> String {
    let mut cleaned = String::with_capacity(text.len().min(MAX_SPEECH_CHARS));
    let mut in_fence = false;

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let line = trimmed.trim_start_matches(['#', '>', '•', '-', '*']).trim();
        if line.is_empty() {
            continue;
        }
        if !cleaned.is_empty() {
            cleaned.push(' ');
        }
        cleaned.push_str(&strip_inline_markdown(line));
        if cleaned.chars().count() >= MAX_SPEECH_CHARS {
            break;
        }
    }

    let trimmed = cleaned.trim();
    if trimmed.chars().count() > MAX_SPEECH_CHARS {
        let truncated: String = trimmed.chars().take(MAX_SPEECH_CHARS).collect();
        format!("{truncated}…")
    } else {
        trimmed.to_owned()
    }
}

#[cfg_attr(not(any(all(windows, feature = "voice-native"), test)), allow(dead_code))]
fn strip_inline_markdown(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        // Convert markdown links `[label](url)` to `label`.
        if c == '[' {
            if let Some(close_bracket) = chars[i + 1..].iter().position(|&ch| ch == ']') {
                let label_end = i + 1 + close_bracket;
                if chars.get(label_end + 1) == Some(&'(') {
                    if let Some(close_paren) = chars[label_end + 2..].iter().position(|&ch| ch == ')') {
                        for &ch in &chars[i + 1..label_end] {
                            out.push(ch);
                        }
                        i = label_end + 2 + close_paren + 1;
                        continue;
                    }
                }
            }
        }
        if !matches!(c, '*' | '_' | '`' | '~') {
            out.push(c);
        }
        i += 1;
    }
    out
}

/// Silent no-op TTS engine used when native speech isn't available or disabled.
#[derive(Debug, Default)]
pub struct NoopTts;

impl TtsEngine for NoopTts {
    fn label(&self) -> &str {
        "noop"
    }

    fn speak(&self, _text: &str) -> Result<(), VoiceError> {
        Ok(())
    }

    fn stop(&self) {}
}

/// Recording mock TTS engine for unit tests.
#[cfg(test)]
#[derive(Debug, Default)]
pub struct MockTts {
    pub spoken: std::sync::Mutex<Vec<String>>,
    pub stops: std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
impl TtsEngine for MockTts {
    fn label(&self) -> &str {
        "mock-tts"
    }

    fn speak(&self, text: &str) -> Result<(), VoiceError> {
        let clean = sanitize_for_speech(text);
        if !clean.is_empty() {
            if let Ok(mut guard) = self.spoken.lock() {
                guard.push(clean);
            }
        }
        Ok(())
    }

    fn stop(&self) {
        self.stops
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(all(windows, feature = "voice-native"))]
mod native {
    use std::sync::mpsc as std_mpsc;
    use std::thread::JoinHandle;
    use tokio::sync::mpsc;

    use super::{sanitize_for_speech, TtsEngine};
    use crate::voice::VoiceError;

    enum TtsCmd {
        Speak(String),
        Stop,
        Shutdown,
    }

    /// Windows WinRT/SAPI speech synthesizer confined to its own OS thread.
    pub struct WindowsNativeTts {
        tx: mpsc::Sender<TtsCmd>,
        join: Option<JoinHandle<()>>,
    }

    impl WindowsNativeTts {
        pub fn new(rate: f32, volume: f32) -> Result<Self, VoiceError> {
            let (tx, mut rx) = mpsc::channel::<TtsCmd>(16);
            let (ready_tx, ready_rx) = std_mpsc::sync_channel::<Result<(), VoiceError>>(1);

            let join = std::thread::Builder::new()
                .name("friday-tts".to_owned())
                .spawn(move || {
                    let mut engine = match tts::Tts::default() {
                        Ok(t) => t,
                        Err(err) => {
                            let _ = ready_tx.send(Err(VoiceError::Tts(format!(
                                "Windows TTS init failed: {err}"
                            ))));
                            return;
                        }
                    };
                    let mapped_rate = (engine.normal_rate() * rate).clamp(engine.min_rate(), engine.max_rate());
                    let _ = engine.set_rate(mapped_rate);
                    let mapped_vol = (engine.max_volume() * volume).clamp(engine.min_volume(), engine.max_volume());
                    let _ = engine.set_volume(mapped_vol);
                    let _ = ready_tx.send(Ok(()));

                    while let Some(cmd) = rx.blocking_recv() {
                        match cmd {
                            TtsCmd::Speak(text) => {
                                if let Err(err) = engine.speak(text, true) {
                                    tracing::warn!("TTS speak failed: {err}");
                                }
                            }
                            TtsCmd::Stop => {
                                let _ = engine.stop();
                            }
                            TtsCmd::Shutdown => {
                                let _ = engine.stop();
                                break;
                            }
                        }
                    }
                })
                .map_err(|e| VoiceError::Tts(format!("failed to spawn TTS thread: {e}")))?;

            match ready_rx.recv() {
                Ok(Ok(())) => Ok(Self {
                    tx,
                    join: Some(join),
                }),
                Ok(Err(err)) => {
                    let _ = join.join();
                    Err(err)
                }
                Err(_) => {
                    let _ = join.join();
                    Err(VoiceError::Tts("TTS thread exited during startup".to_owned()))
                }
            }
        }
    }

    impl TtsEngine for WindowsNativeTts {
        fn label(&self) -> &str {
            "windows-tts"
        }

        fn speak(&self, text: &str) -> Result<(), VoiceError> {
            let clean = sanitize_for_speech(text);
            if clean.is_empty() {
                return Ok(());
            }
            self.tx
                .try_send(TtsCmd::Speak(clean))
                .map_err(|_| VoiceError::Tts("TTS queue busy".to_owned()))
        }

        fn stop(&self) {
            let _ = self.tx.try_send(TtsCmd::Stop);
        }
    }

    impl Drop for WindowsNativeTts {
        fn drop(&mut self) {
            let _ = self.tx.try_send(TtsCmd::Shutdown);
            if let Some(join) = self.join.take() {
                let _ = join.join();
            }
        }
    }
}

/// Build the platform TTS engine (Windows native speech or silent fallback elsewhere).
pub fn build_tts(voice_cfg: &VoiceConfig) -> (Arc<dyn TtsEngine>, Option<String>) {
    #[cfg(all(windows, feature = "voice-native"))]
    {
        match native::WindowsNativeTts::new(voice_cfg.tts_rate, voice_cfg.tts_volume) {
            Ok(engine) => (Arc::new(engine), None),
            Err(err) => (
                Arc::new(NoopTts),
                Some(format!("TTS unavailable ({err}); continuing muted.")),
            ),
        }
    }
    #[cfg(not(all(windows, feature = "voice-native")))]
    {
        let _ = voice_cfg;
        (Arc::new(NoopTts), None)
    }
}
