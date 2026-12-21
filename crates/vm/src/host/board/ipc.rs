//! Local request/response transport. Each connection carries one v1 request.
//! Frame pixels follow the JSON response in a second length-prefixed record.
use super::{Command, Host};
use serde::Deserialize;
use serde_json::json;
use std::io::{self, Read, Write};
use std::os::unix::{
    fs::{MetadataExt, PermissionsExt},
    net::{UnixListener, UnixStream},
};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::thread;
use std::time::Duration;

pub struct Server {
    path: PathBuf,
    id: (u64, u64),
    stop: Arc<AtomicBool>,
    worker: Option<thread::JoinHandle<()>>,
}

impl Server {
    /// Bind in an existing owner-private directory. Never unlink a stale
    /// socket on startup or replace an unrelated file on shutdown.
    pub fn bind(path: &Path, host: Host) -> io::Result<Self> {
        let dir = path
            .parent()
            .ok_or(io::ErrorKind::InvalidInput)?
            .metadata()?;
        if dir.mode() & 0o077 != 0 {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        let listener = UnixListener::bind(path)?;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
        let info = path.symlink_metadata()?;
        if dir.uid() != info.uid() {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        listener.set_nonblocking(true)?;
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let worker = thread::Builder::new()
            .name("rax-board-ipc".into())
            .spawn(move || {
                while !flag.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((socket, _)) => {
                            let _ = serve(socket, &host);
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(2))
                        }
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                }
            })?;
        Ok(Self {
            path: path.to_owned(),
            id: (info.dev(), info.ino()),
            stop,
            worker: Some(worker),
        })
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        if let Ok(info) = self.path.symlink_metadata()
            && (info.dev(), info.ino()) == self.id
        {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[derive(Deserialize)]
struct Request {
    v: u8,
    #[serde(flatten)]
    body: serde_json::Value,
}

fn send(socket: &mut UnixStream, bytes: &[u8]) -> io::Result<()> {
    socket.write_all(&(bytes.len() as u32).to_be_bytes())?;
    socket.write_all(bytes)
}

fn serve(mut socket: UnixStream, host: &Host) -> io::Result<()> {
    // macOS can inherit the listener's nonblocking mode on accept.
    // Framed reads and writes must wait for the peer up to the timeout.
    socket.set_nonblocking(false)?;

    let timeout = Some(Duration::from_millis(500));
    socket.set_read_timeout(timeout)?;
    socket.set_write_timeout(timeout)?;

    let mut size = [0; 4];
    socket.read_exact(&mut size)?;
    let n = u32::from_be_bytes(size) as usize;
    if n > 32768 {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut data = vec![0; n];
    socket.read_exact(&mut data)?;
    let mut pixels = None;
    let reply = match serde_json::from_slice::<Request>(&data) {
        Ok(Request { v: 1, body }) => match body["op"].as_str() {
            Some("frame") => match host.frame() {
                Some(f) if body["after"].as_u64() != Some(f.sequence) => {
                    pixels = Some(f.pixels.clone());
                    json!({"width":f.width,"height":f.height,"stride":f.stride,"format":"xrgb8888_le",
                           "sequence":f.sequence,"timestamp_ns":f.timestamp_ns,"bytes":f.pixels.len()})
                }
                _ => json!({"bytes":0}),
            },
            Some("status") => json!({"paused":host.paused(),"stopped":host.stopped()}),
            Some("console") => json!({"bytes":host.console()}),
            _ => match serde_json::from_value::<Command>(body) {
                Ok(command) => match host.submit(command) {
                    Ok(()) => json!({"queued":true}),
                    Err(e) => json!({"error":e.to_string()}),
                },
                Err(e) => json!({"error":e.to_string()}),
            },
        },
        _ => json!({"error":"expected RAX board protocol v1"}),
    };
    send(&mut socket, reply.to_string().as_bytes())?;
    if let Some(bytes) = pixels {
        send(&mut socket, &bytes)?;
    }
    Ok(())
}
