//! Process / URL launching without any shell.
//!
//! Apps are started with `std::process::Command` directly (no `cmd.exe /C`, no PowerShell);
//! URLs are handed to `ShellExecuteW` with the `open` verb after the executor has validated
//! scheme and host, so the OS dispatches them to the registered protocol handler only.

use std::io;
use std::process::{Command, Stdio};

use url::Url;

use crate::config::AppEntry;

/// Abstraction over side-effecting launches so the executor can be tested without spawning.
pub trait Launcher: Send + Sync {
    fn launch_app(&self, entry: &AppEntry) -> io::Result<()>;
    fn open_url(&self, url: &Url) -> io::Result<()>;
}

/// Real implementation used by the application.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemLauncher;

impl Launcher for SystemLauncher {
    fn launch_app(&self, entry: &AppEntry) -> io::Result<()> {
        let mut child = Command::new(entry.path.trim())
            .args(&entry.args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        // Reap the child in the background so it never lingers as a zombie / leaked handle.
        std::thread::Builder::new()
            .name("friday-child-reaper".to_owned())
            .spawn(move || {
                let _ = child.wait();
            })?;
        Ok(())
    }

    fn open_url(&self, url: &Url) -> io::Result<()> {
        shell_open(url.as_str())
    }
}

#[cfg(windows)]
fn shell_open(target: &str) -> io::Result<()> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::UI::Shell::ShellExecuteW;
    use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

    if target.contains('\0') {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "URL contains NUL"));
    }
    let verb: Vec<u16> = OsStr::new("open").encode_wide().chain(Some(0)).collect();
    let file: Vec<u16> = OsStr::new(target).encode_wide().chain(Some(0)).collect();
    // SAFETY: both buffers are valid NUL-terminated UTF-16 strings that outlive the call; the
    // optional parameters are null as permitted by the ShellExecuteW contract.
    let result = unsafe {
        ShellExecuteW(
            std::ptr::null_mut(),
            verb.as_ptr(),
            file.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            SW_SHOWNORMAL,
        )
    };
    // Per the docs, values > 32 indicate success.
    let code = result as isize;
    if code > 32 {
        Ok(())
    } else {
        Err(io::Error::other(format!("ShellExecuteW failed (code {code})")))
    }
}

#[cfg(not(windows))]
fn shell_open(target: &str) -> io::Result<()> {
    // Development fallback (Linux/macOS): direct exec of the desktop opener, still no shell.
    let opener = if cfg!(target_os = "macos") { "open" } else { "xdg-open" };
    let mut child = Command::new(opener)
        .arg(target)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}
