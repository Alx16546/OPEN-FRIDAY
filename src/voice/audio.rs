//! Audio capture, resampling to 16 kHz mono, RMS metering, and WAV encoding (`hound`).

use std::io::Cursor;
use std::sync::Arc;

use hound::{SampleFormat, WavSpec, WavWriter};

use crate::voice::VoiceError;

pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Captured audio normalized to 16 kHz mono floating-point PCM (`-1.0..=1.0`).
#[derive(Debug, Clone, PartialEq)]
pub struct AudioBuffer {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

impl AudioBuffer {
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

pub type LevelCallback = Arc<dyn Fn(f32) + Send + Sync>;

/// Mix interleaved multi-channel audio down to mono and linearly resample to 16 kHz.
#[cfg_attr(not(any(all(windows, feature = "voice-native"), test)), allow(dead_code))]
pub fn downsample_to_16k_mono(interleaved: &[f32], channels: u16, src_rate: u32) -> Vec<f32> {
    let ch = usize::from(channels.max(1));
    if interleaved.is_empty() || src_rate == 0 {
        return Vec::new();
    }
    let frames = interleaved.len() / ch;
    if frames == 0 {
        return Vec::new();
    }

    let mut mono = Vec::with_capacity(frames);
    for frame in interleaved.chunks_exact(ch) {
        let sum: f32 = frame.iter().copied().sum();
        mono.push((sum / ch as f32).clamp(-1.0, 1.0));
    }

    if src_rate == TARGET_SAMPLE_RATE {
        return mono;
    }

    let ratio = src_rate as f64 / f64::from(TARGET_SAMPLE_RATE);
    let out_len = ((frames as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let idx = src_pos.floor() as usize;
        let frac = (src_pos - idx as f64) as f32;
        let s0 = mono.get(idx).copied().unwrap_or(0.0);
        let s1 = mono.get(idx + 1).copied().unwrap_or(s0);
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

/// Root-mean-square level normalized to `0.0..=1.0` (boosted gently for speech visibility).
#[cfg_attr(not(any(all(windows, feature = "voice-native"), test)), allow(dead_code))]
pub fn rms_level(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mean_sq = samples.iter().map(|&s| s * s).sum::<f32>() / samples.len() as f32;
    (mean_sq.sqrt() * 3.0).clamp(0.0, 1.0)
}

/// Encode 16 kHz mono f32 PCM samples into a 16-bit signed integer RIFF/WAVE buffer.
pub fn encode_wav_16khz_mono(samples: &[f32]) -> Result<Vec<u8>, VoiceError> {
    let spec = WavSpec {
        channels: 1,
        sample_rate: TARGET_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut writer = WavWriter::new(&mut cursor, spec)
            .map_err(|e| VoiceError::Audio(format!("WAV init failed: {e}")))?;
        for &sample in samples {
            let clamped = sample.clamp(-1.0, 1.0);
            let pcm = (clamped * f32::from(i16::MAX)) as i16;
            writer
                .write_sample(pcm)
                .map_err(|e| VoiceError::Audio(format!("WAV write failed: {e}")))?;
        }
        writer
            .finalize()
            .map_err(|e| VoiceError::Audio(format!("WAV finalize failed: {e}")))?;
    }
    Ok(cursor.into_inner())
}

#[cfg(all(windows, feature = "voice-native"))]
mod capture {
    use std::sync::mpsc;
    use std::sync::{Arc, Mutex};
    use std::thread::JoinHandle;
    use std::time::Instant;

    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use cpal::SampleFormat as CpalFormat;

    use super::{downsample_to_16k_mono, rms_level, AudioBuffer, LevelCallback, TARGET_SAMPLE_RATE};
    use crate::voice::VoiceError;

    pub struct RecorderHandle {
        stop_tx: mpsc::SyncSender<()>,
        join: JoinHandle<Result<AudioBuffer, VoiceError>>,
    }

    impl RecorderHandle {
        pub fn start(max_record_secs: u64, on_level: LevelCallback) -> Result<Self, VoiceError> {
            let (stop_tx, stop_rx) = mpsc::sync_channel::<()>(1);
            let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), VoiceError>>(1);
            let max_samples = (max_record_secs as usize).saturating_mul(TARGET_SAMPLE_RATE as usize);

            let join = std::thread::Builder::new()
                .name("friday-mic".to_owned())
                .spawn(move || run_capture(max_samples, on_level, stop_rx, ready_tx))
                .map_err(|e| VoiceError::Audio(format!("failed to spawn mic thread: {e}")))?;

            match ready_rx.recv() {
                Ok(Ok(())) => Ok(Self { stop_tx, join }),
                Ok(Err(err)) => {
                    let _ = join.join();
                    Err(err)
                }
                Err(_) => {
                    let _ = join.join();
                    Err(VoiceError::Audio("microphone thread exited unexpectedly".to_owned()))
                }
            }
        }

        pub fn stop(self) -> Result<AudioBuffer, VoiceError> {
            let _ = self.stop_tx.try_send(());
            self.join
                .join()
                .map_err(|_| VoiceError::Audio("microphone thread panicked".to_owned()))?
        }
    }

    fn run_capture(
        max_samples: usize,
        on_level: LevelCallback,
        stop_rx: mpsc::Receiver<()>,
        ready_tx: mpsc::SyncSender<Result<(), VoiceError>>,
    ) -> Result<AudioBuffer, VoiceError> {
        let host = cpal::default_host();
        let Some(device) = host.default_input_device() else {
            let _ = ready_tx.send(Ok(()));
            let _ = stop_rx.recv();
            return Ok(AudioBuffer {
                sample_rate: TARGET_SAMPLE_RATE,
                samples: Vec::new(),
            });
        };
        let config = match device.default_input_config() {
            Ok(c) => c,
            Err(err) => {
                let e = VoiceError::Audio(format!("no default microphone format: {err}"));
                let _ = ready_tx.send(Err(VoiceError::Audio(e.to_string())));
                return Err(e);
            }
        };

        let channels = config.channels();
        let src_rate = config.sample_rate();
        let fmt = config.sample_format();
        let buffer = Arc::new(Mutex::new(Vec::<f32>::new()));
        let last_emit = Arc::new(Mutex::new(Instant::now()));

        let push_chunk = {
            let buffer = Arc::clone(&buffer);
            let on_level = Arc::clone(&on_level);
            let last_emit = Arc::clone(&last_emit);
            move |interleaved: Vec<f32>| {
                let chunk = downsample_to_16k_mono(&interleaved, channels, src_rate);
                let level = rms_level(&chunk);
                if let Ok(mut buf) = buffer.lock() {
                    let remaining = max_samples.saturating_sub(buf.len());
                    if remaining > 0 {
                        let take = chunk.len().min(remaining);
                        buf.extend_from_slice(&chunk[..take]);
                    }
                }
                if let Ok(mut t) = last_emit.lock() {
                    if t.elapsed().as_millis() >= 50 {
                        *t = Instant::now();
                        on_level(level);
                    }
                }
            }
        };

        let stream_cfg = config.into();
        let err_cb = |err| tracing::warn!("microphone stream error: {err}");
        let stream_res = match fmt {
            CpalFormat::F32 => {
                let push = push_chunk;
                device.build_input_stream(
                    stream_cfg,
                    move |data: &[f32], _| push(data.to_vec()),
                    err_cb,
                    None,
                )
            }
            CpalFormat::I16 => {
                let push = push_chunk;
                device.build_input_stream(
                    stream_cfg,
                    move |data: &[i16], _| {
                        let converted = data
                            .iter()
                            .map(|&s| f32::from(s) / f32::from(i16::MAX))
                            .collect();
                        push(converted);
                    },
                    err_cb,
                    None,
                )
            }
            CpalFormat::U16 => {
                let push = push_chunk;
                device.build_input_stream(
                    stream_cfg,
                    move |data: &[u16], _| {
                        let converted = data
                            .iter()
                            .map(|&s| (f32::from(s) - 32768.0) / 32768.0)
                            .collect();
                        push(converted);
                    },
                    err_cb,
                    None,
                )
            }
            other => {
                let e = VoiceError::Audio(format!("unsupported microphone format: {other:?}"));
                let _ = ready_tx.send(Err(VoiceError::Audio(e.to_string())));
                return Err(e);
            }
        };

        let stream = match stream_res {
            Ok(s) => s,
            Err(err) => {
                let e = VoiceError::Audio(format!("failed to open microphone: {err}"));
                let _ = ready_tx.send(Err(VoiceError::Audio(e.to_string())));
                return Err(e);
            }
        };

        if let Err(err) = stream.play() {
            let e = VoiceError::Audio(format!("failed to start microphone: {err}"));
            let _ = ready_tx.send(Err(VoiceError::Audio(e.to_string())));
            return Err(e);
        }

        let _ = ready_tx.send(Ok(()));
        let _ = stop_rx.recv();
        drop(stream);
        on_level(0.0);

        let samples = buffer
            .lock()
            .map(|b| b.clone())
            .unwrap_or_default();
        Ok(AudioBuffer {
            sample_rate: TARGET_SAMPLE_RATE,
            samples,
        })
    }
}

#[cfg(not(all(windows, feature = "voice-native")))]
mod capture {
    use super::{AudioBuffer, LevelCallback, TARGET_SAMPLE_RATE};
    use crate::voice::VoiceError;

    /// Non-Windows / headless fallback recorder that completes cleanly without audio hardware.
    pub struct RecorderHandle {
        on_level: LevelCallback,
    }

    impl RecorderHandle {
        pub fn start(_max_record_secs: u64, on_level: LevelCallback) -> Result<Self, VoiceError> {
            on_level(0.0);
            Ok(Self { on_level })
        }

        pub fn stop(self) -> Result<AudioBuffer, VoiceError> {
            (self.on_level)(0.0);
            Ok(AudioBuffer {
                sample_rate: TARGET_SAMPLE_RATE,
                samples: Vec::new(),
            })
        }
    }
}

pub use capture::RecorderHandle;

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn downsamples_stereo_48k_to_mono_16k() {
        // 48000 stereo frames = 1 second at 48 kHz -> ~16000 mono frames at 16 kHz.
        let input: Vec<f32> = vec![0.5; 48_000 * 2];
        let out = downsample_to_16k_mono(&input, 2, 48_000);
        assert_eq!(out.len(), 16_000);
        assert!(out.iter().all(|&s| (s - 0.5).abs() < 1e-4));

        // Mono at target rate passes through unchanged.
        let mono = vec![0.1, -0.2, 0.3];
        assert_eq!(downsample_to_16k_mono(&mono, 1, 16_000), mono);
        assert!(downsample_to_16k_mono(&[], 2, 48_000).is_empty());
    }

    #[test]
    fn rms_level_is_clamped() {
        assert_eq!(rms_level(&[]), 0.0);
        assert_eq!(rms_level(&[0.0; 16]), 0.0);
        assert_eq!(rms_level(&[1.0; 16]), 1.0);
        let quiet = rms_level(&[0.1; 16]);
        assert!(quiet > 0.25 && quiet < 0.35, "quiet={quiet}");
    }

    #[test]
    fn wav_encoding_roundtrips_with_hound() {
        let samples = vec![0.0, 0.25, -0.25, 0.75, -0.75];
        let bytes = encode_wav_16khz_mono(&samples).unwrap();
        assert!(bytes.starts_with(b"RIFF"));
        let mut reader = hound::WavReader::new(Cursor::new(bytes)).unwrap();
        assert_eq!(reader.spec().channels, 1);
        assert_eq!(reader.spec().sample_rate, TARGET_SAMPLE_RATE);
        let decoded: Vec<i16> = reader.samples::<i16>().map(Result::unwrap).collect();
        assert_eq!(decoded.len(), samples.len());
        assert!((decoded[1] - (0.25 * 32767.0) as i16).abs() <= 1);
    }
}
