//! Embedded pure-Rust local LLM engine (`candle` + `tokenizers`).
//!
//! Runs quantized GGUF models directly in-process on CPU with zero external apps (no Ollama,
//! no OpenAI key, no Python runtime). Model weights are downloaded lazily on first use with
//! atomic temp-file writes and can be unloaded from RAM anytime when switching to a boost
//! backend (Ollama / OpenAI).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::config::{EmbeddedLlmConfig, EmbeddedPreset};
use crate::core::client::{ChatMessage, ChatRole};
use crate::core::messages::ModelState;

/// Curated download metadata for a preset quantized model.
#[cfg_attr(not(any(feature = "embedded-llm", test)), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PresetSpec {
    pub id: &'static str,
    pub approx_size_mb: u32,
    pub gguf_url: &'static str,
    pub tokenizer_url: &'static str,
}

#[cfg_attr(not(any(feature = "embedded-llm", test)), allow(dead_code))]
pub fn preset_spec(preset: EmbeddedPreset) -> PresetSpec {
    match preset {
        EmbeddedPreset::Qwen25_05b => PresetSpec {
            id: "qwen2.5-0.5b",
            approx_size_mb: 398,
            gguf_url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
            tokenizer_url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/tokenizer.json",
        },
        EmbeddedPreset::Qwen25_15b => PresetSpec {
            id: "qwen2.5-1.5b",
            approx_size_mb: 986,
            gguf_url: "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
            tokenizer_url: "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/main/tokenizer.json",
        },
        EmbeddedPreset::Llama32_1b => PresetSpec {
            id: "llama3.2-1b",
            approx_size_mb: 808,
            gguf_url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            tokenizer_url: "https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/resolve/main/tokenizer.json",
        },
    }
}

/// Resolve the local `(model.gguf, tokenizer.json)` paths for the configured embedded model.
#[cfg_attr(not(any(feature = "embedded-llm", test)), allow(dead_code))]
pub fn resolve_paths(cfg: &EmbeddedLlmConfig, data_dir: &Path) -> (PathBuf, PathBuf) {
    let base = data_dir.join("models").join(cfg.preset.id());
    let model = cfg
        .model_path
        .clone()
        .unwrap_or_else(|| base.join("model.gguf"));
    let tokenizer = cfg
        .tokenizer_path
        .clone()
        .unwrap_or_else(|| base.join("tokenizer.json"));
    (model, tokenizer)
}

#[cfg_attr(not(any(feature = "embedded-llm", test)), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    ChatMl,
    Llama3,
}

/// Render chat messages using the prompt template expected by the loaded model family.
#[cfg_attr(not(any(feature = "embedded-llm", test)), allow(dead_code))]
pub fn format_prompt(messages: &[ChatMessage], family: ModelFamily) -> String {
    let mut out = String::new();
    match family {
        ModelFamily::ChatMl => {
            for msg in messages {
                let role = match msg.role {
                    ChatRole::System => "system",
                    ChatRole::User => "user",
                    ChatRole::Assistant => "assistant",
                };
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&msg.content);
                out.push_str("<|im_end|>\n");
            }
            out.push_str("<|im_start|>assistant\n");
        }
        ModelFamily::Llama3 => {
            out.push_str("<|begin_of_text|>");
            for msg in messages {
                let role = match msg.role {
                    ChatRole::System => "system",
                    ChatRole::User => "user",
                    ChatRole::Assistant => "assistant",
                };
                out.push_str("<|start_header_id|>");
                out.push_str(role);
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(&msg.content);
                out.push_str("<|eot_id|>");
            }
            out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        }
    }
    out
}

pub type ModelStateCallback = Arc<dyn Fn(ModelState) + Send + Sync>;

fn display_label(cfg: &EmbeddedLlmConfig) -> String {
    if let Some(custom) = &cfg.model_path {
        let name = custom
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("custom.gguf");
        format!("built-in · {name}")
    } else {
        format!("built-in · {}", cfg.preset.id())
    }
}

#[cfg(feature = "embedded-llm")]
mod engine {
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex as StdMutex};
    use std::time::{Duration, Instant};

    use candle_core::quantized::gguf_file;
    use candle_core::{Device, Tensor};
    use candle_transformers::generation::LogitsProcessor;
    use candle_transformers::models::{quantized_llama, quantized_qwen2, quantized_qwen3};
    use futures_util::StreamExt;
    use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};
    use tokio::sync::{mpsc, Mutex as AsyncMutex};

    use super::{display_label, format_prompt, preset_spec, resolve_paths, ModelFamily, ModelStateCallback};
    use crate::config::EmbeddedLlmConfig;
    use crate::core::client::{ChatMessage, ClientError, MAX_RESPONSE_BYTES};
    use crate::core::messages::ModelState;

    enum ModelWeightsArch {
        Qwen2(quantized_qwen2::ModelWeights),
        Qwen3(quantized_qwen3::ModelWeights),
        Llama(quantized_llama::ModelWeights),
    }

    impl ModelWeightsArch {
        fn forward(&mut self, x: &Tensor, index_pos: usize) -> candle_core::Result<Tensor> {
            match self {
                ModelWeightsArch::Qwen2(m) => m.forward(x, index_pos),
                ModelWeightsArch::Qwen3(m) => m.forward(x, index_pos),
                ModelWeightsArch::Llama(m) => m.forward(x, index_pos),
            }
        }

        fn clear_kv_cache(&mut self) {
            match self {
                ModelWeightsArch::Qwen2(m) => m.clear_kv_cache(),
                ModelWeightsArch::Qwen3(m) => m.clear_kv_cache(),
                ModelWeightsArch::Llama(m) => m.clear_kv_cache(),
            }
        }

        fn family(&self) -> ModelFamily {
            match self {
                ModelWeightsArch::Qwen2(_) | ModelWeightsArch::Qwen3(_) => ModelFamily::ChatMl,
                ModelWeightsArch::Llama(_) => ModelFamily::Llama3,
            }
        }

        fn arch_name(&self) -> &'static str {
            match self {
                ModelWeightsArch::Qwen2(_) => "qwen2",
                ModelWeightsArch::Qwen3(_) => "qwen3",
                ModelWeightsArch::Llama(_) => "llama",
            }
        }
    }

    struct LoadedModel {
        weights: ModelWeightsArch,
        tokenizer: Tokenizer,
        eos_ids: Vec<u32>,
        arch: String,
    }

    pub struct EmbeddedEngine {
        cfg: EmbeddedLlmConfig,
        data_dir: PathBuf,
        max_tokens: u32,
        temperature: f32,
        loaded: Arc<StdMutex<Option<LoadedModel>>>,
        op_lock: Arc<AsyncMutex<()>>,
        label: String,
    }

    impl EmbeddedEngine {
        pub fn new(
            cfg: EmbeddedLlmConfig,
            data_dir: PathBuf,
            max_tokens: u32,
            temperature: f32,
        ) -> Self {
            let label = display_label(&cfg);
            Self {
                cfg,
                data_dir,
                max_tokens,
                temperature,
                loaded: Arc::new(StdMutex::new(None)),
                op_lock: Arc::new(AsyncMutex::new(())),
                label,
            }
        }

        pub fn label(&self) -> &str {
            &self.label
        }

        pub fn initial_state(&self) -> ModelState {
            let preset = self.cfg.preset.id().to_owned();
            if let Ok(guard) = self.loaded.lock() {
                if let Some(m) = guard.as_ref() {
                    return ModelState::Ready {
                        preset,
                        arch: m.arch.clone(),
                    };
                }
            }
            let (model_path, tok_path) = resolve_paths(&self.cfg, &self.data_dir);
            if model_path.is_file() && tok_path.is_file() {
                ModelState::Cached { preset }
            } else {
                ModelState::NotDownloaded {
                    preset,
                    size_mb: preset_spec(self.cfg.preset).approx_size_mb,
                }
            }
        }

        pub async fn ensure_downloaded(
            &self,
            on_state: &ModelStateCallback,
            cancel: &Arc<AtomicBool>,
        ) -> Result<(PathBuf, PathBuf), ClientError> {
            let _guard = self.op_lock.lock().await;
            self.download_missing(on_state, cancel).await
        }

        async fn download_missing(
            &self,
            on_state: &ModelStateCallback,
            cancel: &Arc<AtomicBool>,
        ) -> Result<(PathBuf, PathBuf), ClientError> {
            let (model_path, tok_path) = resolve_paths(&self.cfg, &self.data_dir);
            let spec = preset_spec(self.cfg.preset);

            if model_path.is_file() && tok_path.is_file() {
                return Ok((model_path, tok_path));
            }
            if self.cfg.model_path.is_some() && !model_path.is_file() {
                return Err(ClientError::ModelNotReady(format!(
                    "configured model_path '{}' does not exist",
                    model_path.display()
                )));
            }
            if self.cfg.tokenizer_path.is_some() && !tok_path.is_file() {
                return Err(ClientError::ModelNotReady(format!(
                    "configured tokenizer_path '{}' does not exist",
                    tok_path.display()
                )));
            }

            if !tok_path.is_file() {
                download_file_atomic(spec.tokenizer_url, &tok_path, "tokenizer.json", on_state, cancel).await?;
            }
            if !model_path.is_file() {
                download_file_atomic(spec.gguf_url, &model_path, spec.id, on_state, cancel).await?;
            }

            on_state(ModelState::Cached {
                preset: spec.id.to_owned(),
            });
            Ok((model_path, tok_path))
        }

        pub async fn unload(&self) {
            let _guard = self.op_lock.lock().await;
            let mut guard = self.loaded.lock().unwrap_or_else(|e| e.into_inner());
            *guard = None;
        }

        pub async fn stream_chat(
            &self,
            messages: &[ChatMessage],
            deltas: &mpsc::Sender<String>,
            cancel: Arc<AtomicBool>,
            on_state: ModelStateCallback,
        ) -> Result<String, ClientError> {
            let _guard = self.op_lock.lock().await;

            let (model_path, tok_path) = resolve_paths(&self.cfg, &self.data_dir);
            if !(model_path.is_file() && tok_path.is_file()) {
                if self.cfg.auto_download {
                    self.download_missing(&on_state, &cancel).await?;
                } else {
                    let msg = format!(
                        "Embedded model '{}' is not downloaded yet. Click 'Download AI' or set auto_download: true.",
                        self.cfg.preset.id()
                    );
                    on_state(ModelState::NotDownloaded {
                        preset: self.cfg.preset.id().to_owned(),
                        size_mb: preset_spec(self.cfg.preset).approx_size_mb,
                    });
                    return Err(ClientError::ModelNotReady(msg));
                }
            }

            if cancel.load(Ordering::Relaxed) {
                return Err(ClientError::Cancelled);
            }

            let needs_load = self
                .loaded
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_none();
            if needs_load {
                let preset_id = self.cfg.preset.id().to_owned();
                on_state(ModelState::Loading {
                    preset: preset_id.clone(),
                });
                let mp = model_path.clone();
                let tp = tok_path.clone();
                let loaded_ref = Arc::clone(&self.loaded);
                let arch = tokio::task::spawn_blocking(move || -> Result<String, ClientError> {
                    let model = load_model_from_files(&mp, &tp)?;
                    let arch = model.arch.clone();
                    let mut guard = loaded_ref.lock().unwrap_or_else(|e| e.into_inner());
                    *guard = Some(model);
                    Ok(arch)
                })
                .await
                .map_err(|e| ClientError::Inference(format!("model loader task failed: {e}")))??;

                on_state(ModelState::Ready {
                    preset: preset_id,
                    arch,
                });
            }

            let loaded_ref = Arc::clone(&self.loaded);
            let msgs = messages.to_vec();
            let deltas = deltas.clone();
            let cfg = self.cfg.clone();
            let max_tokens = self.max_tokens;
            let temperature = self.temperature;

            tokio::task::spawn_blocking(move || {
                let mut guard = loaded_ref.lock().unwrap_or_else(|e| e.into_inner());
                let Some(model) = guard.as_mut() else {
                    return Err(ClientError::ModelNotReady(
                        "embedded model was unloaded before inference".to_owned(),
                    ));
                };
                run_generation(model, &msgs, &cfg, max_tokens, temperature, &deltas, &cancel)
            })
            .await
            .map_err(|e| ClientError::Inference(format!("inference task failed: {e}")))?
        }
    }

    fn load_model_from_files(model_path: &Path, tok_path: &Path) -> Result<LoadedModel, ClientError> {
        let mut file = std::fs::File::open(model_path).map_err(|e| {
            ClientError::ModelNotReady(format!(
                "failed to open GGUF '{}': {e}",
                model_path.display()
            ))
        })?;
        let ct = gguf_file::Content::read(&mut file)
            .map_err(|e| ClientError::Inference(format!("invalid GGUF file: {e}")))?;

        let arch = ct
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .map(String::as_str)
            .unwrap_or("llama")
            .to_ascii_lowercase();

        let gguf_eos = ct
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.to_u32().ok());

        let weights = match arch.as_str() {
            "qwen2" => ModelWeightsArch::Qwen2(
                quantized_qwen2::ModelWeights::from_gguf(ct, &mut file, &Device::Cpu)
                    .map_err(|e| ClientError::Inference(format!("failed to load qwen2 weights: {e}")))?,
            ),
            "qwen3" => ModelWeightsArch::Qwen3(
                quantized_qwen3::ModelWeights::from_gguf(ct, &mut file, &Device::Cpu)
                    .map_err(|e| ClientError::Inference(format!("failed to load qwen3 weights: {e}")))?,
            ),
            "llama" => ModelWeightsArch::Llama(
                quantized_llama::ModelWeights::from_gguf(ct, &mut file, &Device::Cpu)
                    .map_err(|e| ClientError::Inference(format!("failed to load llama weights: {e}")))?,
            ),
            other => {
                return Err(ClientError::Inference(format!(
                    "unsupported GGUF architecture '{other}' (supported: qwen2, qwen3, llama)"
                )))
            }
        };

        let tokenizer = tokenizers::from_file(tok_path).map_err(|e| {
            ClientError::Inference(format!(
                "failed to load tokenizer '{}': {e}",
                tok_path.display()
            ))
        })?;

        let mut eos_ids = Vec::new();
        if let Some(id) = gguf_eos {
            eos_ids.push(id);
        }
        for tok in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>"] {
            if let Some(id) = tokenizer.token_to_id(tok) {
                if !eos_ids.contains(&id) {
                    eos_ids.push(id);
                }
            }
        }

        let arch_name = weights.arch_name().to_owned();
        Ok(LoadedModel {
            weights,
            tokenizer,
            eos_ids,
            arch: arch_name,
        })
    }

    fn run_generation(
        model: &mut LoadedModel,
        messages: &[ChatMessage],
        cfg: &EmbeddedLlmConfig,
        max_tokens: u32,
        temperature: f32,
        deltas: &mpsc::Sender<String>,
        cancel: &AtomicBool,
    ) -> Result<String, ClientError> {
        let prompt = format_prompt(messages, model.weights.family());
        let encodings = model
            .tokenizer
            .encode(prompt.as_str(), &EncodeOptions::default())
            .wait()
            .map_err(|e| ClientError::Inference(format!("tokenization failed: {e}")))?;
        let raw_ids = encodings
            .first()
            .ok_or_else(|| ClientError::Inference("tokenizer returned empty output".to_owned()))?
            .ids();
        if raw_ids.is_empty() {
            return Err(ClientError::Inference("prompt encoded to 0 tokens".to_owned()));
        }

        let max_prompt_tokens = cfg
            .max_context_tokens
            .saturating_sub(max_tokens as usize)
            .max(128);
        let prompt_ids: Vec<u32> = if raw_ids.len() > max_prompt_tokens {
            raw_ids[raw_ids.len() - max_prompt_tokens..].to_vec()
        } else {
            raw_ids.to_vec()
        };

        let result = generate_tokens(
            model,
            &prompt_ids,
            cfg,
            max_tokens,
            temperature,
            deltas,
            cancel,
        );
        // Always release KV cache memory immediately after each turn.
        model.weights.clear_kv_cache();
        result
    }

    fn generate_tokens(
        model: &mut LoadedModel,
        prompt_ids: &[u32],
        cfg: &EmbeddedLlmConfig,
        max_tokens: u32,
        temperature: f32,
        deltas: &mpsc::Sender<String>,
        cancel: &AtomicBool,
    ) -> Result<String, ClientError> {
        if cancel.load(Ordering::Relaxed) {
            return Err(ClientError::Cancelled);
        }

        model.weights.clear_kv_cache();
        let input = Tensor::new(prompt_ids, &Device::Cpu)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| ClientError::Inference(e.to_string()))?;
        let mut logits = model
            .weights
            .forward(&input, 0)
            .and_then(|t| t.squeeze(0))
            .map_err(|e| ClientError::Inference(e.to_string()))?;

        let temp = (temperature > 0.01).then_some(f64::from(temperature));
        let mut logits_processor = LogitsProcessor::new(cfg.seed, temp, Some(cfg.top_p));
        let mut decode_stream = model
            .tokenizer
            .decode_stream(Vec::new(), DecodeOptions::default());

        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens.min(256) as usize);
        let mut full_output = String::new();
        let mut pos = prompt_ids.len();

        for _ in 0..max_tokens {
            if cancel.load(Ordering::Relaxed) {
                return Err(ClientError::Cancelled);
            }

            if cfg.repeat_penalty > 1.0 && cfg.repeat_last_n > 0 && !generated.is_empty() {
                let start = generated.len().saturating_sub(cfg.repeat_last_n);
                logits = candle_transformers::utils::apply_repeat_penalty(
                    &logits,
                    cfg.repeat_penalty,
                    &generated[start..],
                )
                .map_err(|e| ClientError::Inference(e.to_string()))?;
            }

            let next_token = logits_processor
                .sample(&logits)
                .map_err(|e| ClientError::Inference(e.to_string()))?;
            if model.eos_ids.contains(&next_token) {
                break;
            }
            generated.push(next_token);

            if let Ok(Some(piece)) = decode_stream.step(&[next_token]) {
                if !piece.is_empty() {
                    if full_output.len() + piece.len() > MAX_RESPONSE_BYTES {
                        return Err(ClientError::TooLarge);
                    }
                    full_output.push_str(&piece);
                    if deltas.blocking_send(piece).is_err() {
                        return Err(ClientError::Cancelled);
                    }
                }
            }

            let step_input = Tensor::new(&[next_token], &Device::Cpu)
                .and_then(|t| t.unsqueeze(0))
                .map_err(|e| ClientError::Inference(e.to_string()))?;
            logits = model
                .weights
                .forward(&step_input, pos)
                .and_then(|t| t.squeeze(0))
                .map_err(|e| ClientError::Inference(e.to_string()))?;
            pos = pos.saturating_add(1);
        }

        Ok(full_output)
    }

    async fn download_file_atomic(
        url: &str,
        dest: &Path,
        display_name: &str,
        on_state: &ModelStateCallback,
        cancel: &Arc<AtomicBool>,
    ) -> Result<(), ClientError> {
        // `ring` is intentionally used instead of `aws-lc-rs` to avoid cmake/NASM on Windows.
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();

        let parent = dest.parent().ok_or_else(|| {
            ClientError::ModelNotReady(format!("invalid model path '{}'", dest.display()))
        })?;
        std::fs::create_dir_all(parent).map_err(|e| {
            ClientError::ModelNotReady(format!("failed to create '{}': {e}", parent.display()))
        })?;

        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(20))
            .user_agent(concat!("open-friday/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|e| ClientError::Build(e.to_string()))?;

        let resp = client.get(url).send().await?;
        let status = resp.status();
        if !status.is_success() {
            return Err(ClientError::Http {
                status: status.as_u16(),
                body: format!("failed to download {display_name} from {url}"),
            });
        }
        let total_bytes = resp.content_length();
        on_state(ModelState::Downloading {
            file: display_name.to_owned(),
            downloaded_bytes: 0,
            total_bytes,
        });

        let mut tmp = tempfile::NamedTempFile::new_in(parent).map_err(|e| {
            ClientError::ModelNotReady(format!("failed to create temp file: {e}"))
        })?;

        let mut stream = resp.bytes_stream();
        let mut downloaded_bytes = 0u64;
        let mut last_report = Instant::now();

        while let Some(chunk) = stream.next().await {
            if cancel.load(Ordering::Relaxed) {
                return Err(ClientError::Cancelled);
            }
            let chunk = chunk?;
            tmp.write_all(&chunk).map_err(|e| {
                ClientError::ModelNotReady(format!("failed writing {display_name}: {e}"))
            })?;
            downloaded_bytes = downloaded_bytes.saturating_add(chunk.len() as u64);
            if last_report.elapsed() >= Duration::from_millis(200) {
                last_report = Instant::now();
                on_state(ModelState::Downloading {
                    file: display_name.to_owned(),
                    downloaded_bytes,
                    total_bytes,
                });
            }
        }

        tmp.flush().map_err(|e| {
            ClientError::ModelNotReady(format!("failed flushing {display_name}: {e}"))
        })?;
        tmp.as_file().sync_all().map_err(|e| {
            ClientError::ModelNotReady(format!("failed syncing {display_name}: {e}"))
        })?;
        tmp.persist(dest).map_err(|e| {
            ClientError::ModelNotReady(format!("failed saving '{}': {}", dest.display(), e.error))
        })?;

        on_state(ModelState::Downloading {
            file: display_name.to_owned(),
            downloaded_bytes,
            total_bytes: total_bytes.or(Some(downloaded_bytes)),
        });
        Ok(())
    }

    #[cfg(test)]
    pub fn try_load_for_test(model_path: &Path, tok_path: &Path) -> Result<(), ClientError> {
        let _ = load_model_from_files(model_path, tok_path)?;
        Ok(())
    }
}

#[cfg(not(feature = "embedded-llm"))]
mod engine {
    use std::path::PathBuf;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    use tokio::sync::mpsc;

    use super::{display_label, ModelStateCallback};
    use crate::config::EmbeddedLlmConfig;
    use crate::core::client::{ChatMessage, ClientError};
    use crate::core::messages::ModelState;

    pub struct EmbeddedEngine {
        label: String,
    }

    impl EmbeddedEngine {
        pub fn new(
            cfg: EmbeddedLlmConfig,
            _data_dir: PathBuf,
            _max_tokens: u32,
            _temperature: f32,
        ) -> Self {
            Self {
                label: display_label(&cfg),
            }
        }

        pub fn label(&self) -> &str {
            &self.label
        }

        pub fn initial_state(&self) -> ModelState {
            ModelState::Unavailable("Built without 'embedded-llm' feature".to_owned())
        }

        pub async fn ensure_downloaded(
            &self,
            on_state: &ModelStateCallback,
            _cancel: &Arc<AtomicBool>,
        ) -> Result<(PathBuf, PathBuf), ClientError> {
            let msg = "Binary built without embedded-llm feature".to_owned();
            on_state(ModelState::Unavailable(msg.clone()));
            Err(ClientError::ModelNotReady(msg))
        }

        pub async fn unload(&self) {}

        pub async fn stream_chat(
            &self,
            _messages: &[ChatMessage],
            _deltas: &mpsc::Sender<String>,
            _cancel: Arc<AtomicBool>,
            on_state: ModelStateCallback,
        ) -> Result<String, ClientError> {
            let msg = "Binary built without embedded-llm feature".to_owned();
            on_state(ModelState::Unavailable(msg.clone()));
            Err(ClientError::ModelNotReady(msg))
        }
    }
}

pub use engine::EmbeddedEngine;

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn preset_catalog_has_https_urls() {
        for p in [
            EmbeddedPreset::Qwen25_05b,
            EmbeddedPreset::Qwen25_15b,
            EmbeddedPreset::Llama32_1b,
        ] {
            let spec = preset_spec(p);
            assert_eq!(spec.id, p.id());
            assert!(spec.approx_size_mb > 100);
            assert!(spec.gguf_url.starts_with("https://"));
            assert!(spec.tokenizer_url.starts_with("https://"));
        }
    }

    #[test]
    fn resolve_paths_defaults_and_overrides() {
        let dir = Path::new("/tmp/openfriday");
        let cfg = EmbeddedLlmConfig::default();
        let (m, t) = resolve_paths(&cfg, dir);
        assert_eq!(m, dir.join("models/qwen2.5-0.5b/model.gguf"));
        assert_eq!(t, dir.join("models/qwen2.5-0.5b/tokenizer.json"));

        let custom = EmbeddedLlmConfig {
            model_path: Some(PathBuf::from("/opt/my.gguf")),
            tokenizer_path: Some(PathBuf::from("/opt/tok.json")),
            ..EmbeddedLlmConfig::default()
        };
        let (m, t) = resolve_paths(&custom, dir);
        assert_eq!(m, PathBuf::from("/opt/my.gguf"));
        assert_eq!(t, PathBuf::from("/opt/tok.json"));
    }

    #[test]
    fn formats_chatml_and_llama3_prompts() {
        let msgs = [
            ChatMessage::new(ChatRole::System, "You are FRIDAY."),
            ChatMessage::new(ChatRole::User, "Hello"),
        ];
        let chatml = format_prompt(&msgs, ModelFamily::ChatMl);
        assert!(chatml.starts_with("<|im_start|>system\nYou are FRIDAY.<|im_end|>\n"));
        assert!(chatml.contains("<|im_start|>user\nHello<|im_end|>\n"));
        assert!(chatml.ends_with("<|im_start|>assistant\n"));

        let llama = format_prompt(&msgs, ModelFamily::Llama3);
        assert!(llama.starts_with("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"));
        assert!(llama.contains("<|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|>"));
        assert!(llama.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
    }

    #[cfg(feature = "embedded-llm")]
    #[test]
    fn corrupt_gguf_returns_error_not_panic() {
        use crate::core::client::ClientError;
        let dir = tempfile::tempdir().unwrap();
        let bad_model = dir.path().join("bad.gguf");
        let bad_tok = dir.path().join("tok.json");
        std::fs::write(&bad_model, b"not a gguf file").unwrap();
        std::fs::write(&bad_tok, b"{}").unwrap();
        let err = engine::try_load_for_test(&bad_model, &bad_tok).unwrap_err();
        assert!(matches!(err, ClientError::Inference(_)), "{err:?}");
    }
}
