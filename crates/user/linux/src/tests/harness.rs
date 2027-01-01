//! A spawned process whose system calls tests drive through [`dispatch`]
//! without executing guest code, plus helpers to write guest code and run.

use super::loader::{Seg, image, image32};
use crate::abi::{LinuxAbi, Sysno};
use crate::loader::ImageFile;
use crate::syscall::Outcome;
use crate::{LinuxConfig, LinuxProcess};
use rax_user_core::image::elf::{
    EM_386, EM_AARCH64, EM_ARM, EM_RISCV, EM_X86_64, ET_EXEC, PF_R, PF_W, PF_X,
};
use rax_user_core::mm::Perms;

pub(crate) const P: u64 = 4096;
const PROT_READ: u64 = 1;
const PROT_WRITE: u64 = 2;
const RW: u64 = PROT_READ | PROT_WRITE;
const MAP_SHARED: u64 = 1;
const MAP_PRIVATE: u64 = 2;
const MAP_ANONYMOUS: u64 = 0x20;
const AT_FDCWD: u64 = -100i64 as u64;

/// Base of the program's executable segment (`[CODE, CODE + 8 KiB)`).
pub(crate) const CODE: u64 = 0x40_0000;
/// Base of the program's writable data segment (`[DATA, DATA + 8 KiB)`).
pub(crate) const DATA: u64 = 0x60_0000;

/// `e_flags` of an ARM EABI version 5 image with the hard-float ABI
/// (`EF_ARM_EABI_VER5 | EF_ARM_ABI_FLOAT_HARD`), as toolchains emit.
pub(crate) const ARM_EABI5_HARD_FLOAT: u32 = 0x0500_0400;

pub(crate) struct Harness {
    pub proc: LinuxProcess,
    pub scratch: u64,
    files: Vec<std::path::PathBuf>,
}

impl Drop for Harness {
    fn drop(&mut self) {
        for f in &self.files {
            let _ = std::fs::remove_file(f);
        }
        if !self.proc.state.ipc.ns.dir().as_os_str().is_empty() {
            let _ = std::fs::remove_dir_all(self.proc.state.ipc.ns.dir());
        }
        #[cfg(unix)]
        if let Some(h) = &self.proc.state.fsnotify {
            let _ = std::fs::remove_dir_all(h.dir());
        }
    }
}

impl Harness {
    pub(crate) fn new(abi: LinuxAbi) -> Self {
        Self::with_fsnotify(abi, None)
    }

    /// A harness whose inotify instances come from `backend` (`None`: an
    /// emulated namespace of its own).
    pub(crate) fn with_fsnotify(abi: LinuxAbi, backend: Option<crate::fsnotify::Backend>) -> Self {
        Self::configured(abi, backend, Default::default(), None, false)
    }

    pub(crate) fn with_console(
        abi: LinuxAbi,
        console: rax_user_core::console::CapturedConsole,
    ) -> Self {
        Self::configured(
            abi,
            None,
            rax_user_core::console::Console::Captured(console),
            None,
            false,
        )
    }

    pub(crate) fn with_supplied(abi: LinuxAbi, files: rax_user_core::supplied_fs::Files) -> Self {
        let console = rax_user_core::console::CapturedConsole::new(Vec::new(), 1 << 20).unwrap();
        Self::configured(
            abi,
            None,
            rax_user_core::console::Console::Captured(console),
            Some(files),
            false,
        )
    }

    pub(crate) fn embedded(abi: LinuxAbi) -> Self {
        Self::embedded_with_supplied(abi, Default::default())
    }

    pub(crate) fn embedded_with_supplied(
        abi: LinuxAbi,
        files: rax_user_core::supplied_fs::Files,
    ) -> Self {
        let console = rax_user_core::console::CapturedConsole::new(Vec::new(), 1 << 20).unwrap();
        Self::configured(
            abi,
            None,
            rax_user_core::console::Console::Captured(console),
            Some(files),
            true,
        )
    }

    fn configured(
        abi: LinuxAbi,
        backend: Option<crate::fsnotify::Backend>,
        console: rax_user_core::console::Console,
        files: Option<rax_user_core::supplied_fs::Files>,
        embedded: bool,
    ) -> Self {
        let segs = [
            Seg::load(CODE, 0, 0x2000, 0x2000, PF_R | PF_X),
            Seg::load(DATA, 0x2000, 0x1000, 0x2000, PF_R | PF_W),
        ];
        let bytes = match abi {
            LinuxAbi::X86_64 => image(EM_X86_64, ET_EXEC, 0x40_1000, &segs, None),
            LinuxAbi::Aarch64 => image(EM_AARCH64, ET_EXEC, 0x40_1000, &segs, None),
            LinuxAbi::Riscv64 => image(EM_RISCV, ET_EXEC, 0x40_1000, &segs, None),
            LinuxAbi::I386 => image32(EM_386, ET_EXEC, 0x40_1000, &segs),
            LinuxAbi::Arm => {
                let mut b = image32(EM_ARM, ET_EXEC, 0x40_1000, &segs);
                b[36..40].copy_from_slice(&ARM_EABI5_HARD_FLOAT.to_le_bytes());
                b
            }
        };
        let mut config = if embedded {
            LinuxConfig::embedded("/prog", vec![b"prog".to_vec()], vec![], vec![], 1 << 20).unwrap()
        } else {
            LinuxConfig::new("/prog", vec![b"prog".to_vec()], vec![])
        };
        config.console = console;
        if files.is_some() {
            config.cwd = "/".into();
        }
        config.supplied_files = files;
        if !embedded {
            config.arena_bytes = 256 << 20;
        }
        config.seed = Some(1);
        if !embedded {
            // A System V IPC namespace of its own: harnesses run in parallel in
            // one host process.
            static IPC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = IPC.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir =
                std::env::temp_dir().join(format!("rax-user-ipc-test-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            config.ipc_dir = Some(dir);
            // And an emulated file-system notification namespace of its own.
            let notify = std::env::temp_dir()
                .join(format!("rax-user-fsnotify-test-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&notify);
            config.fsnotify = backend.unwrap_or(crate::fsnotify::Backend::Emulated(Some(notify)));
        }
        let proc = LinuxProcess::spawn(config, ImageFile::new(bytes, "/prog")).unwrap();
        let mut h = Harness {
            proc,
            scratch: 0,
            files: Vec::new(),
        };
        // The compatibility ABIs have mmap2 (i386's old mmap takes a
        // structure, ARM EABI has none); fd -1 as a 32-bit register holds
        // it.
        h.scratch = if abi.is_compat() {
            h.ok(
                Sysno::Mmap2,
                &[
                    0,
                    P,
                    RW,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    u64::from(u32::MAX),
                    0,
                ],
            )
        } else {
            h.ok(
                Sysno::Mmap,
                &[0, P, RW, MAP_PRIVATE | MAP_ANONYMOUS, u64::MAX, 0],
            )
        };
        h
    }

    pub(crate) fn abi(&self) -> LinuxAbi {
        self.proc.state.abi
    }

    /// Raw result register value, as a signed integer.
    pub(crate) fn call(&mut self, s: Sysno, args: &[u64]) -> i64 {
        match self.dispatch(s, args) {
            Outcome::Return(v) => v as i64,
            other => panic!("{s:?} did not return: {other:?}"),
        }
    }

    /// The final outcome of a call of the first thread, sleeping on the
    /// host while it sleeps.
    pub(crate) fn dispatch(&mut self, s: Sysno, args: &[u64]) -> Outcome {
        self.dispatch_on(0, s, args)
    }

    /// The final outcome of a call of thread `idx`.
    pub(crate) fn dispatch_on(&mut self, idx: usize, s: Sysno, args: &[u64]) -> Outcome {
        let mut a = [0u64; 6];
        a[..args.len()].copy_from_slice(args);
        let nr = self.abi().number(s).unwrap();
        self.proc.dispatch_to_completion(idx, nr, a)
    }

    /// Runs a call of thread `idx` as the scheduler would: `Some(result
    /// register)` if it completed, `None` if the thread now sleeps.
    pub(crate) fn start(&mut self, idx: usize, s: Sysno, args: &[u64]) -> Option<i64> {
        let mut a = [0u64; 6];
        a[..args.len()].copy_from_slice(args);
        let nr = self.abi().number(s).unwrap();
        let tid = self.proc.threads[idx].tid;
        self.proc.syscall(idx, crate::syscall::Call::new(nr, a));
        // A thread that exited is gone from the list.
        let idx = self.proc.threads.iter().position(|t| t.tid == tid)?;
        self.proc.threads[idx]
            .blocked
            .is_none()
            .then(|| self.result(idx))
    }

    /// Thread `idx`'s result register, as a signed integer.
    pub(crate) fn result(&self, idx: usize) -> i64 {
        self.proc.threads[idx].cpu.syscall_return_value() as i64
    }

    /// The list index of the thread with TID `tid`.
    pub(crate) fn index_of(&self, tid: i32) -> usize {
        self.proc
            .threads
            .iter()
            .position(|t| t.tid == tid)
            .expect("thread exists")
    }

    pub(crate) fn ok(&mut self, s: Sysno, args: &[u64]) -> u64 {
        let r = self.call(s, args);
        assert!(r >= 0, "{s:?}{args:x?} failed with errno {}", -r);
        r as u64
    }

    pub(crate) fn err(&mut self, s: Sysno, args: &[u64]) -> i32 {
        let r = self.call(s, args);
        assert!(r < 0, "{s:?}{args:x?} succeeded with {r:#x}");
        (-r) as i32
    }

    /// Close `end`, the last descriptor for one end of a pipe, and wait until `peer`,
    /// the other end, has hung up. The system call behind the wait lets the requests of
    /// io_uring see it.
    #[cfg(unix)]
    pub(crate) fn hang_up(&mut self, end: u64, peer: u64) {
        self.ok(Sysno::Close, &[end]);
        self.await_hang_up(peer);
        self.ok(Sysno::Getpid, &[]);
    }

    /// Wait until the other end of the pipe `fd` has no descriptor. A process that
    /// another test starts has copies of all host descriptors, also of those that are
    /// close-on-exec, until it runs its program.
    #[cfg(unix)]
    pub(crate) fn await_hang_up(&self, fd: u64) {
        use crate::filesystem::fd::FileObject;
        use std::os::fd::AsRawFd;

        let file = self.proc.state.fds.file(fd as i32).unwrap();
        let host_fd = match &file.object {
            FileObject::PipeRead(end) => end.as_raw_fd(),
            FileObject::PipeWrite(end) => end.as_raw_fd(),
            _ => panic!("descriptor {fd} is not a pipe of the host"),
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        loop {
            let ready = crate::host::poll(&[(host_fd, false, false)], 0).unwrap();
            if ready[0].hangup || ready[0].error {
                return;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "a descriptor for the other end of {fd} is still open"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    pub(crate) fn anon(&mut self, len: u64, prot: u64, shared: bool) -> u64 {
        let kind = if shared { MAP_SHARED } else { MAP_PRIVATE };
        self.ok(
            Sysno::Mmap,
            &[0, len, prot, kind | MAP_ANONYMOUS, u64::MAX, 0],
        )
    }

    /// Creates a host file of `len` bytes of `fill` and opens it in the
    /// guest with `flags`.
    pub(crate) fn file(&mut self, name: &str, len: usize, fill: u8, flags: u64) -> u64 {
        let path = std::env::temp_dir().join(format!(
            "rax-user-mm-{}-{name}-{:?}",
            std::process::id(),
            self.abi()
        ));
        std::fs::write(&path, vec![fill; len]).unwrap();
        self.files.push(path.clone());
        let mut s = path.to_string_lossy().into_owned().into_bytes();
        s.push(0);
        self.proc.state.space.write_raw(self.scratch, &s).unwrap();
        self.ok(Sysno::Openat, &[AT_FDCWD, self.scratch, flags, 0])
    }

    pub(crate) fn map_file(&mut self, fd: u64, len: u64, prot: u64, kind: u64) -> u64 {
        self.ok(Sysno::Mmap, &[0, len, prot, kind, fd, 0])
    }

    pub(crate) fn fill(&self, addr: u64, len: u64, byte: u8) {
        self.proc
            .state
            .space
            .write(addr, &vec![byte; len as usize])
            .unwrap();
    }

    pub(crate) fn byte(&self, addr: u64) -> u8 {
        let mut b = [0u8];
        self.proc.state.space.read(addr, &mut b).unwrap();
        b[0]
    }

    pub(crate) fn perms(&self, addr: u64) -> Perms {
        self.proc.state.space.vma_at(addr).unwrap().perms
    }
}

pub(crate) fn each_abi(f: impl Fn(LinuxAbi)) {
    for abi in LinuxAbi::ALL {
        f(abi);
    }
}
