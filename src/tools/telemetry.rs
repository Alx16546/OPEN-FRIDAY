//! Real-time system telemetry.
//!
//! A dedicated tokio task samples CPU/RAM/disk/network with `sysinfo` every `interval` and
//! publishes snapshots two ways:
//! * a **bounded** `mpsc` channel to the UI (`try_send`: if the UI is behind, the sample is
//!   dropped rather than blocking or growing memory), and
//! * a `watch` channel holding the latest snapshot for tools (`system_stats`).
//!
//! `sysinfo` refreshes are synchronous syscalls, so each sample runs on the blocking pool.

use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::Serialize;
use sysinfo::{Disks, Networks, System};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;

use super::power::{self, BatteryStatus};

/// Callback used to wake the UI after publishing new data.
pub type Repaint = Arc<dyn Fn() + Send + Sync>;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DiskStat {
    pub mount: String,
    pub total_bytes: u64,
    pub available_bytes: u64,
}

impl DiskStat {
    pub fn used_fraction(&self) -> f32 {
        if self.total_bytes == 0 {
            0.0
        } else {
            (self.total_bytes.saturating_sub(self.available_bytes)) as f32 / self.total_bytes as f32
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TelemetrySnapshot {
    pub cpu_percent: f32,
    pub core_count: usize,
    pub mem_used_bytes: u64,
    pub mem_total_bytes: u64,
    pub swap_used_bytes: u64,
    pub swap_total_bytes: u64,
    pub disks: Vec<DiskStat>,
    pub net_rx_bytes_per_sec: u64,
    pub net_tx_bytes_per_sec: u64,
    pub uptime_secs: u64,
    pub battery: Option<BatteryStatus>,
}

impl TelemetrySnapshot {
    pub fn mem_fraction(&self) -> f32 {
        if self.mem_total_bytes == 0 {
            0.0
        } else {
            self.mem_used_bytes as f32 / self.mem_total_bytes as f32
        }
    }
}

/// Owns the sysinfo handles so their internal buffers are reused across samples.
pub struct TelemetrySampler {
    system: Option<System>,
    disks: Option<Disks>,
    networks: Option<Networks>,
    last_net_sample: Instant,
    samples: u64,
}

impl Default for TelemetrySampler {
    fn default() -> Self {
        Self::new()
    }
}

impl TelemetrySampler {
    const DISK_REFRESH_EVERY: u64 = 10;

    pub fn new() -> Self {
        let system = match System::new() {
            Ok(mut sys) => {
                sys.refresh_cpu_usage();
                sys.refresh_memory();
                Some(sys)
            }
            Err(err) => {
                tracing::warn!("sysinfo System init failed: {err}");
                None
            }
        };
        Self {
            system,
            disks: Disks::new_with_refreshed_list().ok(),
            networks: Networks::new_with_refreshed_list().ok(),
            last_net_sample: Instant::now(),
            samples: 0,
        }
    }

    /// Take one sample. Blocking (syscalls); call from a blocking context.
    pub fn sample(&mut self) -> TelemetrySnapshot {
        let (cpu_percent, core_count, mem_used_bytes, mem_total_bytes, swap_used_bytes, swap_total_bytes) =
            match self.system.as_mut() {
                Some(sys) => {
                    sys.refresh_cpu_usage();
                    sys.refresh_memory();
                    (
                        sys.global_cpu_usage().clamp(0.0, 100.0),
                        sys.cpus().len(),
                        sys.used_memory(),
                        sys.total_memory(),
                        sys.used_swap(),
                        sys.total_swap(),
                    )
                }
                None => (0.0, 0, 0, 0, 0, 0),
            };

        let elapsed = self.last_net_sample.elapsed().as_secs_f64().max(0.001);
        self.last_net_sample = Instant::now();
        let (rx, tx) = match self.networks.as_mut() {
            Some(nets) => {
                nets.refresh(true);
                nets.iter().fold((0u64, 0u64), |(rx, tx), (_, data)| {
                    (rx.saturating_add(data.received()), tx.saturating_add(data.transmitted()))
                })
            }
            None => (0, 0),
        };

        if self.samples.is_multiple_of(Self::DISK_REFRESH_EVERY) {
            if let Some(d) = self.disks.as_mut() {
                d.refresh(true);
            }
        }
        self.samples = self.samples.wrapping_add(1);

        let disks = self
            .disks
            .as_ref()
            .map(|d| {
                let mut out: Vec<DiskStat> = d
                    .into_iter()
                    .filter(|disk| disk.total_space() > 0)
                    .map(|disk| DiskStat {
                        mount: disk.mount_point().to_string_lossy().into_owned(),
                        total_bytes: disk.total_space(),
                        available_bytes: disk.available_space(),
                    })
                    .collect();
                out.sort_by(|a, b| a.mount.cmp(&b.mount));
                out.dedup_by(|a, b| a.mount == b.mount);
                out.truncate(8);
                out
            })
            .unwrap_or_default();

        TelemetrySnapshot {
            cpu_percent,
            core_count,
            mem_used_bytes,
            mem_total_bytes,
            swap_used_bytes,
            swap_total_bytes,
            disks,
            net_rx_bytes_per_sec: (rx as f64 / elapsed) as u64,
            net_tx_bytes_per_sec: (tx as f64 / elapsed) as u64,
            uptime_secs: System::uptime().unwrap_or(0),
            battery: power::battery_status(),
        }
    }
}

/// Spawn the telemetry polling task. It stops when `shutdown` flips to `true` or when both the
/// UI receiver and every watch receiver are gone.
pub fn spawn_telemetry(
    interval: Duration,
    ui_tx: mpsc::Sender<TelemetrySnapshot>,
    latest: watch::Sender<Option<Arc<TelemetrySnapshot>>>,
    repaint: Repaint,
    mut shutdown: watch::Receiver<bool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut sampler = match tokio::task::spawn_blocking(TelemetrySampler::new).await {
            Ok(s) => s,
            Err(e) => {
                tracing::error!("telemetry sampler failed to initialise: {e}");
                return;
            }
        };
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                _ = ticker.tick() => {}
                changed = shutdown.changed() => {
                    if changed.is_err() || *shutdown.borrow() {
                        break;
                    }
                    continue;
                }
            }
            let joined = tokio::task::spawn_blocking(move || {
                let snap = sampler.sample();
                (sampler, snap)
            })
            .await;
            let snap = match joined {
                Ok((s, snap)) => {
                    sampler = s;
                    snap
                }
                Err(e) => {
                    tracing::error!("telemetry sample panicked: {e}");
                    break;
                }
            };
            let shared = Arc::new(snap.clone());
            let watch_alive = latest.send(Some(shared)).is_ok();
            let ui_alive = match ui_tx.try_send(snap) {
                Ok(()) | Err(mpsc::error::TrySendError::Full(_)) => true,
                Err(mpsc::error::TrySendError::Closed(_)) => false,
            };
            if !ui_alive && !watch_alive {
                break;
            }
            repaint();
        }
        tracing::debug!("telemetry task stopped");
    })
}

/// `1536` → `"1.5 KiB"`.
pub fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 6] = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

pub fn format_rate(bytes_per_sec: u64) -> String {
    format!("{}/s", format_bytes(bytes_per_sec))
}

pub fn format_uptime(secs: u64) -> String {
    let days = secs / 86_400;
    let hours = (secs % 86_400) / 3600;
    let mins = (secs % 3600) / 60;
    if days > 0 {
        format!("{days}d {hours}h {mins}m")
    } else {
        format!("{hours}h {mins}m")
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn formats_bytes() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(1023), "1023 B");
        assert_eq!(format_bytes(1536), "1.5 KiB");
        assert_eq!(format_bytes(5 * 1024 * 1024 * 1024), "5.0 GiB");
        assert_eq!(format_rate(2048), "2.0 KiB/s");
    }

    #[test]
    fn formats_uptime() {
        assert_eq!(format_uptime(59), "0h 0m");
        assert_eq!(format_uptime(3_660), "1h 1m");
        assert_eq!(format_uptime(90_000), "1d 1h 0m");
    }

    #[test]
    fn sampler_produces_sane_values() {
        let mut s = TelemetrySampler::new();
        let snap = s.sample();
        assert!(snap.mem_total_bytes > 0);
        assert!(snap.mem_used_bytes <= snap.mem_total_bytes);
        assert!((0.0..=100.0).contains(&snap.cpu_percent));
        assert!((0.0..=1.0).contains(&snap.mem_fraction()));
    }

    #[tokio::test]
    async fn task_publishes_and_stops_on_shutdown() {
        let (ui_tx, mut ui_rx) = mpsc::channel(2);
        let (latest_tx, latest_rx) = watch::channel(None);
        let (stop_tx, stop_rx) = watch::channel(false);
        let handle = spawn_telemetry(
            Duration::from_millis(50),
            ui_tx,
            latest_tx,
            Arc::new(|| {}),
            stop_rx,
        );
        let snap = tokio::time::timeout(Duration::from_secs(10), ui_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(snap.mem_total_bytes > 0);
        assert!(latest_rx.borrow().is_some());
        stop_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(10), handle)
            .await
            .unwrap()
            .unwrap();
    }
}
