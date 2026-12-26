//! Modular async voice I/O subsystem (STT + TTS + push-to-talk capture).

pub mod audio;
pub mod stt;
pub mod tts;

use std::sync::Arc;

use thiserror::Error;

use crate::config::{LlmConfig, VoiceConfig};
use crate::voice::audio::{AudioBuffer, LevelCallback, RecorderHandle};
use crate::voice::stt::SttEngine;
use crate::voice::tts::TtsEngine;

#[derive(Debug, Error)]
pub enum VoiceError {
    #[error("voice disabled")]
    Disabled,
    #[error("audio error: {0}")]
    Audio(String),
    #[error("speech-to-text error: {0}")]
    Stt(String),
    #[cfg_attr(not(all(windows, feature = "voice-native")), allow(dead_code))]
    #[error("text-to-speech error: {0}")]
    Tts(String),
}

/// Coordinates push-to-talk recording, STT transcription, and optional TTS playback.
pub struct VoiceController {
    stt: Arc<dyn SttEngine>,
    tts: Arc<dyn TtsEngine>,
    tts_enabled: bool,
    max_record_secs: u64,
    active_recording: Option<RecorderHandle>,
}

impl VoiceController {
    pub fn from_config(voice_cfg: &VoiceConfig, llm_cfg: &LlmConfig) -> (Self, Vec<String>) {
        let mut warnings = Vec::new();
        let (stt, stt_warn) = stt::build_stt(voice_cfg, llm_cfg);
        if let Some(w) = stt_warn {
            warnings.push(w);
        }
        let (tts, tts_warn) = tts::build_tts(voice_cfg);
        if let Some(w) = tts_warn {
            warnings.push(w);
        }
        (
            Self {
                stt,
                tts,
                tts_enabled: voice_cfg.tts_enabled,
                max_record_secs: voice_cfg.max_record_secs,
                active_recording: None,
            },
            warnings,
        )
    }

    #[cfg(test)]
    pub fn with_engines(
        stt: Arc<dyn SttEngine>,
        tts: Arc<dyn TtsEngine>,
        tts_enabled: bool,
    ) -> Self {
        Self {
            stt,
            tts,
            tts_enabled,
            max_record_secs: 10,
            active_recording: None,
        }
    }

    pub fn is_listening(&self) -> bool {
        self.active_recording.is_some()
    }

    pub fn start_listening(&mut self, on_level: LevelCallback) -> Result<(), VoiceError> {
        if self.active_recording.is_some() {
            return Ok(());
        }
        self.tts.stop();
        let handle = RecorderHandle::start(self.max_record_secs, on_level)?;
        self.active_recording = Some(handle);
        Ok(())
    }

    pub fn stop_listening(&mut self) -> Option<RecorderHandle> {
        self.active_recording.take()
    }

    pub fn stt_engine(&self) -> Arc<dyn SttEngine> {
        Arc::clone(&self.stt)
    }

    pub fn speak(&self, text: &str) {
        if self.tts_enabled {
            if let Err(err) = self.tts.speak(text) {
                tracing::warn!("TTS speak failed: {err}");
            }
        }
    }

    pub fn stop_speaking(&self) {
        self.tts.stop();
    }

    pub fn set_tts_enabled(&mut self, enabled: bool) {
        self.tts_enabled = enabled;
        if !enabled {
            self.tts.stop();
        }
    }

    pub fn tts_enabled(&self) -> bool {
        self.tts_enabled
    }

    #[allow(dead_code)]
    pub fn finish_recording(handle: RecorderHandle) -> Result<AudioBuffer, VoiceError> {
        handle.stop()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::voice::stt::MockStt;
    use crate::voice::tts::{sanitize_for_speech, MockTts};

    #[test]
    fn sanitizes_markdown_for_speech() {
        let input = "# Title\nHello **world**! See [Rust](https://rust-lang.org) and `code`.\n```rust\nfn main() {}\n```\nDone.";
        let out = sanitize_for_speech(input);
        assert_eq!(out, "Title Hello world! See Rust and code. Done.");
        assert!(!out.contains("fn main"));
        assert!(!out.contains("https://"));
    }

    #[tokio::test]
    async fn mock_stt_returns_transcript() {
        let stt = MockStt::new("open notepad");
        let audio = AudioBuffer {
            sample_rate: 16_000,
            samples: Vec::new(),
        };
        assert_eq!(stt.transcribe(audio).await.unwrap(), "open notepad");
    }

    #[test]
    fn mock_tts_and_controller_lifecycle() {
        let tts = Arc::new(MockTts::default());
        let mut ctrl = VoiceController::with_engines(
            Arc::new(MockStt::default()),
            tts.clone(),
            true,
        );
        assert!(ctrl.tts_enabled());
        assert!(!ctrl.is_listening());

        ctrl.speak("**Ready** now");
        assert_eq!(*tts.spoken.lock().unwrap(), vec!["Ready now".to_owned()]);

        ctrl.set_tts_enabled(false);
        assert!(!ctrl.tts_enabled());
        ctrl.speak("Should stay silent");
        assert_eq!(tts.spoken.lock().unwrap().len(), 1);
        assert_eq!(
            tts.stops.load(std::sync::atomic::Ordering::Relaxed),
            1
        );

        ctrl.start_listening(Arc::new(|_| {})).unwrap();
        assert!(ctrl.is_listening());
        let handle = ctrl.stop_listening().unwrap();
        assert!(!ctrl.is_listening());
        let buf = handle.stop().unwrap();
        assert_eq!(buf.sample_rate, 16_000);
    }
}
