//! Battery / power status. Uses `GetSystemPowerStatus` on Windows; other platforms report none.

use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct BatteryStatus {
    /// 0–100, `None` if unknown.
    pub percent: Option<u8>,
    pub on_ac_power: Option<bool>,
    pub charging: bool,
    /// Remaining seconds on battery if known.
    pub seconds_remaining: Option<u32>,
}

#[cfg(windows)]
pub fn battery_status() -> Option<BatteryStatus> {
    use windows_sys::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};

    let mut status = SYSTEM_POWER_STATUS {
        ACLineStatus: 0,
        BatteryFlag: 0,
        BatteryLifePercent: 0,
        SystemStatusFlag: 0,
        BatteryLifeTime: 0,
        BatteryFullLifeTime: 0,
    };
    // SAFETY: `status` is a valid, writable SYSTEM_POWER_STATUS owned by this stack frame and the
    // pointer does not outlive the call.
    let ok = unsafe { GetSystemPowerStatus(&mut status) };
    if ok == 0 {
        return None;
    }
    decode(
        status.ACLineStatus,
        status.BatteryFlag,
        status.BatteryLifePercent,
        status.BatteryLifeTime,
    )
}

#[cfg(not(windows))]
pub fn battery_status() -> Option<BatteryStatus> {
    None
}

/// Decode raw `SYSTEM_POWER_STATUS` fields (pure, unit-testable on any OS).
#[cfg_attr(not(windows), allow(dead_code))]
fn decode(ac_line: u8, flag: u8, percent: u8, life_secs: u32) -> Option<BatteryStatus> {
    const NO_SYSTEM_BATTERY: u8 = 128;
    const UNKNOWN_FLAG: u8 = 255;
    const CHARGING: u8 = 8;
    if flag == UNKNOWN_FLAG || flag & NO_SYSTEM_BATTERY != 0 {
        return None;
    }
    Some(BatteryStatus {
        percent: (percent <= 100).then_some(percent),
        on_ac_power: match ac_line {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        },
        charging: flag & CHARGING != 0,
        seconds_remaining: (life_secs != u32::MAX).then_some(life_secs),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_power_status() {
        assert_eq!(decode(1, 128, 255, u32::MAX), None);
        assert_eq!(decode(0, 255, 50, 100), None);
        let s = decode(1, 8, 80, u32::MAX);
        assert_eq!(
            s,
            Some(BatteryStatus {
                percent: Some(80),
                on_ac_power: Some(true),
                charging: true,
                seconds_remaining: None
            })
        );
        let s = decode(0, 1, 255, 3600);
        assert_eq!(s.and_then(|b| b.percent), None);
        assert_eq!(s.and_then(|b| b.seconds_remaining), Some(3600));
    }
}
