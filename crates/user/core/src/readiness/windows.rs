use super::Descriptor;
use rax_core::time::{Duration, Instant};
use std::ffi::c_void;
use std::io;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};

type Handle = *mut c_void;

const WAIT_OBJECT_0: u32 = 0;
const WAIT_TIMEOUT: u32 = 258;
const WAIT_FAILED: u32 = u32::MAX;
const INFINITE: u32 = u32::MAX;
const MAXIMUM_WAIT_OBJECTS: usize = 64;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateEventW(
        attributes: *const c_void,
        manual_reset: i32,
        initial: i32,
        name: *const u16,
    ) -> Handle;
    fn SetEvent(event: Handle) -> i32;
    fn ResetEvent(event: Handle) -> i32;
    fn WaitForSingleObject(handle: Handle, milliseconds: u32) -> u32;
    fn WaitForMultipleObjects(
        count: u32,
        handles: *const Handle,
        wait_all: i32,
        milliseconds: u32,
    ) -> u32;
}

#[derive(Debug)]
pub(super) struct Pair {
    events: [OwnedHandle; 2],
}

impl Pair {
    pub(super) fn new() -> io::Result<Self> {
        fn event() -> io::Result<OwnedHandle> {
            // SAFETY: null attributes/name create an unnamed,
            // non-inheritable manual-reset event, initially unsignalled.
            let handle = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
            if handle.is_null() {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: valid newly-owned event handle, closed once by RAII.
            Ok(unsafe { OwnedHandle::from_raw_handle(handle) })
        }
        Ok(Self {
            events: [event()?, event()?],
        })
    }

    pub(super) fn descriptor(&self, which: usize) -> Descriptor {
        self.events[which].as_raw_handle() as isize
    }

    pub(super) fn transition(&self, which: usize, on: bool) -> io::Result<()> {
        let handle = self.events[which].as_raw_handle();
        // SAFETY: live event owned by this pair; neither API retains memory.
        let ok = unsafe {
            if on {
                SetEvent(handle)
            } else {
                ResetEvent(handle)
            }
        };
        if ok == 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }
}

pub(super) fn wait_readable(descriptors: &[Descriptor], timeout_ms: i32) -> io::Result<Vec<bool>> {
    let deadline =
        (timeout_ms >= 0).then(|| Instant::now() + Duration::from_millis(timeout_ms as u64));
    // WaitForMultipleObjects rejects duplicate handles. The result scan
    // still follows the original list, retaining duplicate entries.
    let mut unique = descriptors.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let handles: Vec<Handle> = unique.iter().map(|&d| d as Handle).collect();
    loop {
        let mut ready = Vec::with_capacity(descriptors.len());
        for &descriptor in descriptors {
            // SAFETY: borrowed live level-event handle, immediate probe.
            match unsafe { WaitForSingleObject(descriptor as Handle, 0) } {
                WAIT_OBJECT_0 => ready.push(true),
                WAIT_TIMEOUT => ready.push(false),
                WAIT_FAILED => return Err(io::Error::last_os_error()),
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unexpected event wait result",
                    ));
                }
            }
        }
        if ready.iter().any(|&r| r) || deadline.is_some_and(|end| Instant::now() >= end) {
            return Ok(ready);
        }
        let timeout = deadline.map_or(INFINITE, |end| {
            end.saturating_duration_since(Instant::now())
                .as_nanos()
                .div_ceil(1_000_000)
                .min(u128::from(u32::MAX - 1)) as u32
        });
        if handles.len() > MAXIMUM_WAIT_OBJECTS {
            // Windows caps a native wait at 64 handles. Scan all levels at
            // 1 ms intervals for larger sets, rather than omitting handles
            // or waiting only on the first chunk. Signals are level-triggered.
            std::thread::sleep(Duration::from_millis(u64::from(timeout.min(1))));
            continue;
        }
        // SAFETY: nonempty, deduplicated array of <=64 live event handles;
        // count matches the array, wait-any is selected, no pointers retained.
        let result =
            unsafe { WaitForMultipleObjects(handles.len() as u32, handles.as_ptr(), 0, timeout) };
        if result == WAIT_FAILED {
            return Err(io::Error::last_os_error());
        }
        if result != WAIT_TIMEOUT && result >= WAIT_OBJECT_0 + handles.len() as u32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected event wait result",
            ));
        }
    }
}
