//! Closed and host-backed process profiles.

use super::harness::{ENTRY, finish, process, process_with_profile};
use crate::abi::{DarwinAbi, Errno, tables::nr};
use crate::arch::Rv;
use crate::bridge;
use crate::loader::ImageFile;
use crate::mach::{
    ipc::{KObject, Port, Right, disp},
    kr,
    msg::{Message, Sender, bits},
};
use crate::process::{DarwinConfig, DarwinProcess, SpawnError};
use crate::syscall::{Ctx, bsd};
use rax_user_core::{
    console::{CapturedConsole, Console},
    supplied_fs::Files,
};
use std::collections::BTreeMap;
use std::sync::Arc;

#[test]
fn embedded_process_runs_with_virtual_identity_and_denies_host_syscalls() {
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process_with_profile(abi, true);
        assert!(p.proc.vfs.is_closed());
        assert!(!p.proc.bridge.allows_host_services());
        assert_eq!(p.proc.bridge.fd(), None);
        assert_eq!(p.proc.pid, 1000);
        assert_eq!(p.proc.ppid, 0);
        assert_eq!(p.proc.creds, (1000, 1000, 1000, 1000));
        assert_eq!(p.proc.umask, 0o022);
        assert!(!p.proc.config.warn_unhandled());
        assert!(p.proc.vfs.lookup(b"/bounded-test", b"/").is_ok());
        let (tid, mut thread) = p.proc.threads.pop_first().unwrap();
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: 0,
            pc: ENTRY,
        };
        assert_eq!(bsd::call(&mut ctx, nr::GETPID, &[0; 8]), Ok(Rv::one(1000)));
        assert_eq!(bsd::call(&mut ctx, nr::GETPPID, &[0; 8]), Ok(Rv::one(0)));
        for number in [nr::PTRACE, nr::SOCKET] {
            assert_eq!(
                bsd::call(&mut ctx, number, &[u64::MAX; 8]),
                Err(Errno::EPERM)
            );
        }
        assert_eq!(
            bsd::call(&mut ctx, nr::POSIX_SPAWN, &[u64::MAX; 8]),
            Err(Errno::EFAULT)
        );
        p.proc.threads.insert(tid, thread);
        finish(&mut p);
    }
}

#[test]
fn embedded_process_rejects_inconsistent_profiles_before_loading() {
    let base = DarwinConfig::embedded(
        "/test",
        vec![],
        vec![],
        Files::new(BTreeMap::new()).unwrap(),
        CapturedConsole::new(vec![], 32).unwrap(),
    );
    let mut cases = Vec::new();
    let mut c = base.clone();
    c.host_services = true;
    cases.push(c);
    let mut c = base.clone();
    c.root = Some("/".into());
    cases.push(c);
    let mut c = base.clone();
    c.host_job_control = true;
    cases.push(c);
    let mut c = base.clone();
    c.strace = true;
    cases.push(c);
    let mut c = base.clone();
    c.console = Console::Host;
    cases.push(c);
    let mut c = base.clone();
    c.seed = None;
    cases.push(c);
    let mut c = base.clone();
    c.supplied_files = None;
    cases.push(c);
    let mut c = base.clone();
    c.cwd = ".".into();
    cases.push(c);
    let mut c = base;
    c.cwd = "/test".into();
    cases.push(c);
    for config in cases {
        let image = ImageFile {
            path: "/test".into(),
            host_path: "/test".into(),
            vnode_path: "/test".into(),
            bytes: Arc::from(&b"not a Mach-O"[..]),
            file_id: (0, 0),
            slice: None,
        };
        assert!(matches!(
            DarwinProcess::spawn(config, image),
            Err(SpawnError::Configuration(_))
        ));
    }
}

#[test]
fn isolated_bridge_denies_guest_forwarding_and_releases_consumed_rights() {
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process(abi);
        p.proc.bridge = bridge::Bridge::isolated();
        assert!(bridge::io_main(&mut p.proc).is_none());
        bridge::pump(&mut p.proc);
        assert!(p.proc.bridge.fd().is_none());
        let port = Port::new(KObject::None);
        let message = || {
            port.state.lock().unwrap().srights += 1;
            Message {
                bits: bits::set(disp::MOVE_SEND, 0, 0, 0),
                dest: Right::Send(port.clone()),
                reply: None,
                voucher: None,
                voucher_name: 0,
                id: 123,
                body: Vec::new(),
                items: Vec::new(),
                sender: Sender::KERNEL,
                aux: Vec::new(),
            }
        };
        assert_eq!(
            bridge::send(&mut p.proc, message(), Some(0), 0),
            Err(kr::MACH_SEND_INVALID_DEST)
        );
        assert_eq!(port.state.lock().unwrap().srights, 0);
        bridge::forward(&mut p.proc, message());
        assert_eq!(port.state.lock().unwrap().srights, 0);
        assert!(!p.proc.bridge.allows_host_services());
    }
}

#[cfg(not(unix))]
#[test]
fn native_host_profile_is_explicitly_unavailable() {
    assert!(!crate::HOST_SERVICES_AVAILABLE);
    let config = DarwinConfig::new("/unavailable", vec![], vec![]);
    let image = ImageFile {
        path: "/unavailable".into(),
        host_path: "/unavailable".into(),
        vnode_path: "/unavailable".into(),
        bytes: Vec::new().into(),
        file_id: (0, 0),
        slice: None,
    };
    assert!(matches!(
        DarwinProcess::spawn(config, image),
        Err(SpawnError::Configuration(
            "the host-backed Darwin profile requires Unix host services"
        ))
    ));
}

#[cfg(unix)]
#[test]
fn legacy_host_profile_still_executes_static_images() {
    assert!(crate::HOST_SERVICES_AVAILABLE);
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut process = process_with_profile(abi, false);
        assert!(process.proc.config.host_services);
        finish(&mut process);
    }
}
