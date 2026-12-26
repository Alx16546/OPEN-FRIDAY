//! Modular speech-to-text (STT) engines running asynchronously off the UI thread.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use reqwest::multipart::{Form, Part};
use serde_json::Value;

use crate::config::{LlmConfig, Provider, SttProvider, VoiceConfig};
use crate::voice::audio::{encode_wav_16khz_mono, AudioBuffer};
use crate::voice::VoiceError;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

pub trait SttEngine: Send + Sync {
    #[allow(dead_code)]
    fn label(&self) -> &str;
    fn transcribe<'a>(&'a self, audio: AudioBuffer) -> BoxFuture<'a, Result<String, VoiceError>>;
}

/// OpenAI-compatible `/audio/transcriptions` multipart endpoint (OpenAI Whisper, local
/// `whisper.cpp` server, Faster-Whisper server, Groq, etc.).
pub struct WhisperApiStt {
    http: reqwest::Client,
    url: String,
    model: String,
    language: Option<String>,
    api_key: Option<String>,
    label: String,
}

impl WhisperApiStt {
    pub fn new(
        url: String,
        model: String,
        language: Option<String>,
        api_key: Option<String>,
        timeout_secs: u64,
    ) -> Result<Self, VoiceError> {
        // `ring` is intentionally used instead of `aws-lc-rs` to avoid cmake/NASM on Windows.
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(timeout_secs.max(15)))
            .user_agent(concat!("open-friday/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|e| VoiceError::Stt(format!("failed to build STT client: {e}")))?;
        let label = format!("whisper-api · {model}");
        Ok(Self {
            http,
            url,
            model,
            language,
            api_key,
            label,
        })
    }
}

impl SttEngine for WhisperApiStt {
    fn label(&self) -> &str {
        &self.label
    }

    fn transcribe<'a>(&'a self, audio: AudioBuffer) -> BoxFuture<'a, Result<String, VoiceError>> {
        Box::pin(async move {
            if audio.is_empty() {
                return Err(VoiceError::Stt("no audio captured".to_owned()));
            }
            let wav = tokio::task::spawn_blocking(move || encode_wav_16khz_mono(&audio.samples))
                .await
                .map_err(|e| VoiceError::Stt(format!("WAV encoder task failed: {e}")))??;

            let file_part = Part::bytes(wav)
                .file_name("audio.wav")
                .mime_str("audio/wav")
                .map_err(|e| VoiceError::Stt(format!("multipart MIME error: {e}")))?;
            let mut form = Form::new()
                .text("model", self.model.clone())
                .part("file", file_part);
            if let Some(lang) = &self.language {
                if !lang.trim().is_empty() {
                    form = form.text("language", lang.trim().to_owned());
                }
            }

            let mut req = self.http.post(&self.url).multipart(form);
            if let Some(key) = &self.api_key {
                req = req.bearer_auth(key);
            }

            let resp = req
                .send()
                .await
                .map_err(|e| VoiceError::Stt(format!("STT request failed: {e}")))?;
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            if !status.is_success() {
                return Err(VoiceError::Stt(format!(
                    "STT endpoint returned HTTP {status}: {}",
                    body.chars().take(240).collect::<String>()
                )));
            }

            let transcript = serde_json::from_str::<Value>(&body)
                .ok()
                .and_then(|v| v.get("text").and_then(Value::as_str).map(str::to_owned))
                .unwrap_or(body);
            Ok(transcript.trim().to_owned())
        })
    }
}

/// Deterministic mock STT used in tests or when no transcription endpoint is configured.
pub struct MockStt {
    reply: String,
}

impl MockStt {
    pub fn new(reply: impl Into<String>) -> Self {
        Self {
            reply: reply.into(),
        }
    }
}

impl Default for MockStt {
    fn default() -> Self {
        Self::new("system stats")
    }
}

impl SttEngine for MockStt {
    fn label(&self) -> &str {
        "mock-stt"
    }

    fn transcribe<'a>(&'a self, _audio: AudioBuffer) -> BoxFuture<'a, Result<String, VoiceError>> {
        let out = self.reply.clone();
        Box::pin(async move { Ok(out) })
    }
}

/// Explicitly disabled STT engine.
pub struct DisabledStt;

impl SttEngine for DisabledStt {
    fn label(&self) -> &str {
        "disabled"
    }

    fn transcribe<'a>(&'a self, _audio: AudioBuffer) -> BoxFuture<'a, Result<String, VoiceError>> {
        Box::pin(async { Err(VoiceError::Disabled) })
    }
}

/// Build the configured STT engine and return an optional informational/warning notice.
pub fn build_stt(voice_cfg: &VoiceConfig, llm_cfg: &LlmConfig) -> (Arc<dyn SttEngine>, Option<String>) {
    match voice_cfg.stt_provider {
        SttProvider::Disabled => (Arc::new(DisabledStt), None),
        SttProvider::Mock => (
            Arc::new(MockStt::default()),
            Some("Voice STT is running in mock mode.".to_owned()),
        ),
        SttProvider::WhisperApi => {
            let url = resolve_stt_url(voice_cfg, llm_cfg).unwrap_or_else(|| {
                "https://api.openai.com/v1/audio/transcriptions".to_owned()
            });
            match WhisperApiStt::new(
                url,
                voice_cfg.stt_model.clone(),
                voice_cfg.stt_language.clone(),
                llm_cfg.api_key.clone(),
                llm_cfg.request_timeout_secs,
            ) {
                Ok(engine) => (Arc::new(engine), None),
                Err(err) => (
                    Arc::new(MockStt::default()),
                    Some(format!("STT init failed ({err}); falling back to mock STT.")),
                ),
            }
        }
        SttProvider::Auto => {
            if let Some(url) = resolve_stt_url(voice_cfg, llm_cfg) {
                let needs_key = url.starts_with("https://api.openai.com");
                if !needs_key || llm_cfg.api_key.is_some() {
                    if let Ok(engine) = WhisperApiStt::new(
                        url,
                        voice_cfg.stt_model.clone(),
                        voice_cfg.stt_language.clone(),
                        llm_cfg.api_key.clone(),
                        llm_cfg.request_timeout_secs,
                    ) {
                        return (Arc::new(engine), None);
                    }
                }
            }
            (
                Arc::new(MockStt::default()),
                Some(
                    "Voice STT has no Whisper endpoint configured; using mock STT ('system stats'). Set voice.stt_url or OPENAI_API_KEY."
                        .to_owned(),
                ),
            )
        }
    }
}

fn resolve_stt_url(voice_cfg: &VoiceConfig, llm_cfg: &LlmConfig) -> Option<String> {
    let explicit = voice_cfg.stt_url.trim();
    if !explicit.is_empty() {
        return Some(explicit.to_owned());
    }
    if llm_cfg.provider == Provider::OpenAi || llm_cfg.api_key.is_some() {
        let base = llm_cfg.effective_base_url_for(Provider::OpenAi);
        return Some(format!("{base}/audio/transcriptions"));
    }
    None
}
