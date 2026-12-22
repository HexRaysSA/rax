//! Hashing on a second thread while the caller works on the same bytes.
//!
//! Each compression depends on the one before it, so one message cannot use more
//! than one core. Code that also reads, compresses or decodes the bytes it hashes
//! can still do that work at the same time.

use crate::Sha256;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, LazyLock};
use std::thread::{Builder, JoinHandle, available_parallelism, scope};

#[cfg(test)]
mod tests;

const CHUNK: usize = OverlappedSha256::CHUNK;

/// Chunks per message. The caller uses one and the thread hashes one. The others
/// keep both busy when their speeds vary.
const CHUNKS: usize = 4;

/// Shortest message in bytes that is hashed on a thread of its own. A caller that
/// only copies the bytes gains so little that shorter messages do not make up for
/// starting the thread.
const MIN_THREAD_BYTES: u64 = 4 * 1024 * 1024;

/// Bytes that [`digest_while`] hashes between two checks for a failed caller.
const STOP_INTERVAL: usize = 1024 * 1024;

const THREAD_NAME: &str = "sha256";
const THREAD_PANICKED: &str = "the hashing thread panicked";

/// Whether a thread is worth starting for a message of this length.
///
/// On a single CPU the threads would only take turns, at the cost of a switch per
/// chunk. The answer is kept because it takes a few system calls. Hosts without
/// threads, such as `wasm32-unknown-unknown`, cannot answer.
fn use_thread(message_bytes: u64) -> bool {
    static SECOND_CPU: LazyLock<bool> =
        LazyLock::new(|| available_parallelism().is_ok_and(|cpus| cpus.get() > 1));
    message_bytes >= MIN_THREAD_BYTES && *SECOND_CPU
}

/// SHA-256 of a message that the caller produces in chunks and goes on using.
///
/// [`fill`](Self::fill) returns a chunk while a second thread hashes it. Dropping
/// the value stops that thread and waits for it.
///
/// The caller hashes short messages itself, and all messages if the host has one
/// CPU or cannot start a thread.
pub struct OverlappedSha256(Hasher);

enum Hasher {
    Caller { hasher: Sha256, chunk: Chunk },
    Thread(Worker),
}

impl Hasher {
    fn caller() -> Self {
        Self::Caller {
            hasher: Sha256::new(),
            chunk: Chunk::new(),
        }
    }
}

impl OverlappedSha256 {
    /// Size in bytes of the buffer that [`fill`](Self::fill) lends out.
    pub const CHUNK: usize = 64 * 1024;

    /// `message_bytes` is the expected length of the message. It decides where the
    /// message is hashed and does not limit it.
    pub fn new(message_bytes: u64) -> Self {
        let worker = use_thread(message_bytes).then(Worker::start).flatten();
        Self(worker.map_or_else(Hasher::caller, Hasher::Thread))
    }

    /// Lets `read` write the next bytes of the message to the start of a buffer
    /// of [`CHUNK`](Self::CHUNK) bytes, and returns the bytes it reports.
    ///
    /// The buffer holds data from earlier calls. After an error the message is
    /// unchanged, and the call can be repeated.
    ///
    /// # Panics
    ///
    /// Panics if `read` reports more bytes than the buffer holds.
    pub fn fill<E>(
        &mut self,
        read: impl FnOnce(&mut [u8]) -> Result<usize, E>,
    ) -> Result<&[u8], E> {
        match &mut self.0 {
            Hasher::Caller { hasher, chunk } => {
                chunk.fill(read)?;
                hasher.update(chunk.filled());
                Ok(chunk.filled())
            }
            Hasher::Thread(worker) => worker.fill(read),
        }
    }

    /// Waits until the whole message is hashed and returns its digest.
    pub fn finalize(self) -> [u8; 32] {
        match self.0 {
            Hasher::Caller { hasher, .. } => hasher.finalize(),
            Hasher::Thread(mut worker) => worker
                .stop()
                .expect("only `finalize` and `drop` stop the thread")
                .expect(THREAD_PANICKED),
        }
    }
}

struct Chunk {
    bytes: Box<[u8]>,
    length: usize,
}

impl Chunk {
    fn new() -> Self {
        Self {
            bytes: vec![0; CHUNK].into_boxed_slice(),
            length: 0,
        }
    }

    fn fill<E>(&mut self, read: impl FnOnce(&mut [u8]) -> Result<usize, E>) -> Result<(), E> {
        let length = read(&mut self.bytes)?;
        assert!(length <= CHUNK, "{length} bytes in a chunk of {CHUNK}");
        self.length = length;
        Ok(())
    }

    fn filled(&self) -> &[u8] {
        &self.bytes[..self.length]
    }
}

/// The caller's side of the hashing thread.
///
/// Both channels have room for every chunk, so sending never blocks.
struct Worker {
    /// The chunk that `fill` returned last, or the one to fill next.
    chunk: Arc<Chunk>,
    /// Whether `chunk` was sent to the thread.
    sent: bool,
    /// Chunks to hash. The thread returns the digest once this is closed.
    filled: Option<SyncSender<Arc<Chunk>>>,
    /// Chunks that the thread has hashed, in the order they were sent.
    hashed: Receiver<Arc<Chunk>>,
    thread: Option<JoinHandle<[u8; 32]>>,
}

impl Worker {
    /// Returns `None` if the host cannot start a thread.
    fn start() -> Option<Self> {
        let (filled, input) = sync_channel::<Arc<Chunk>>(CHUNKS);
        let (output, hashed) = sync_channel(CHUNKS);
        for _ in 1..CHUNKS {
            output.send(Arc::new(Chunk::new())).ok()?;
        }
        let thread = Builder::new()
            .name(THREAD_NAME.to_owned())
            .spawn(move || {
                let mut hasher = Sha256::new();
                for chunk in input {
                    hasher.update(chunk.filled());
                    // The caller may already have dropped its side.
                    let _ = output.send(chunk);
                }
                hasher.finalize()
            })
            .ok()?;
        Some(Self {
            chunk: Arc::new(Chunk::new()),
            sent: false,
            filled: Some(filled),
            hashed,
            thread: Some(thread),
        })
    }

    fn fill<E>(&mut self, read: impl FnOnce(&mut [u8]) -> Result<usize, E>) -> Result<&[u8], E> {
        if self.sent {
            // Chunks come back in the order they were sent, so this is not the
            // one in `self.chunk`, which was sent last. Its other reference went
            // away when a later chunk took its place there.
            self.chunk = self.hashed.recv().expect(THREAD_PANICKED);
            self.sent = false;
        }
        Arc::get_mut(&mut self.chunk)
            .expect("a chunk that was not sent has one reference")
            .fill(read)?;
        self.filled
            .as_ref()
            .expect("the channel stays open until the thread is stopped")
            .send(Arc::clone(&self.chunk))
            .expect(THREAD_PANICKED);
        self.sent = true;
        Ok(self.chunk.filled())
    }

    /// Closes the channel and waits for the thread, unless that was done before.
    fn stop(&mut self) -> Option<std::thread::Result<[u8; 32]>> {
        self.filled = None;
        self.thread.take().map(JoinHandle::join)
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // The digest is not wanted. A panic of the thread was already reported.
        let _ = self.stop();
    }
}

/// Hashes `data` on a second thread while the caller runs `work`.
///
/// If `work` fails or panics, hashing stops early. The cases in which
/// [`OverlappedSha256`] starts no thread are the same here. The caller then
/// hashes after `work`.
pub fn digest_while<T, E>(
    data: &[u8],
    work: impl FnOnce() -> Result<T, E>,
) -> Result<([u8; 32], T), E> {
    if !use_thread(data.len() as u64) {
        let value = work()?;
        return Ok((Sha256::digest(data), value));
    }

    let stop = AtomicBool::new(false);
    scope(|scope| {
        let thread = Builder::new()
            .name(THREAD_NAME.to_owned())
            .spawn_scoped(scope, || {
                let mut hasher = Sha256::new();
                for part in data.chunks(STOP_INTERVAL) {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    hasher.update(part);
                }
                hasher.finalize()
            });
        // The scope waits for the thread even if `work` fails or panics. On
        // success the thread has ended before this is dropped.
        let _stop = SetOnDrop(&stop);
        let value = work()?;
        let digest = match thread {
            Ok(thread) => thread.join().expect(THREAD_PANICKED),
            Err(_) => Sha256::digest(data),
        };
        Ok((digest, value))
    })
}

struct SetOnDrop<'a>(&'a AtomicBool);

impl Drop for SetOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}
