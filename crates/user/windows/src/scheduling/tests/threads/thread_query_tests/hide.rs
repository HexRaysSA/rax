//! ThreadBasePriority set, and ThreadHideFromDebugger set and read back, as in
//! the Wine conformance test `wine-info.c`. There is no native capture of these
//! set calls to replay.
use super::*;
use crate::nt::status::*;
use crate::objects::Object;

/// NtSetInformationThread takes the first four arguments of the query.
fn set(p: &mut Proc, t: &mut Thread, handle: u64, input: u64, length: u64) -> u32 {
    call(p, t, [handle, 17, input, length, 0])
}

#[test]
fn thread_base_priority_accepts_the_values_of_set_thread_priority() {
    for arch in [WinArch::X64, WinArch::Arm64] {
        let (mut process, mut t, scratch) = setup(arch);
        let p = process.state_mut();
        select(p, arch, "NtSetInformationThread");
        let current = arch.ptr(u64::MAX - 1);
        for (handle, value, length, status, kept) in [
            (current, -2, 4, STATUS_SUCCESS, -2),
            (current, 15, 4, STATUS_SUCCESS, 15),
            (current, 3, 4, STATUS_INVALID_PARAMETER, 15),
            (current, 0, 8, STATUS_INFO_LENGTH_MISMATCH, 15),
            (0xABC, 0, 4, STATUS_INVALID_HANDLE, 15),
        ] {
            p.space.w32(scratch, value as u32).unwrap();
            assert_eq!(call(p, &mut t, [handle, 3, scratch, length, 0]), status);
            assert_eq!(t.relative_priority, kept, "{arch} {value}");
        }
    }
}

fn select(p: &mut Proc, arch: WinArch, name: &str) {
    let module = p.modules.nt_services.as_ref().unwrap().0;
    let table = super::super::table(arch, name, SERVICE);
    p.modules.nt_services = Some((module, table));
}

#[test]
fn thread_suspend_count_reports_the_current_and_another_thread() {
    for arch in [WinArch::X64, WinArch::Arm64] {
        let (mut process, mut t, scratch) = setup(arch);
        let p = process.state_mut();
        let current = arch.ptr(u64::MAX - 1);
        let other = thread::create(p, 0x1000, 0, 0, true).unwrap();
        let other = p.threads.get_mut(&other).unwrap();
        other.suspend = 3;
        let object = other.obj;
        let other = u64::from(p.objects.open_access(object, false, 0x40).unwrap());
        let weak = u64::from(p.objects.open_access(object, false, 0x20).unwrap());
        for (handle, length, status, count) in [
            (current, 4, STATUS_SUCCESS, 0),
            (other, 4, STATUS_SUCCESS, 3),
            (other, 8, STATUS_INFO_LENGTH_MISMATCH, 0xA5A5_A5A5),
            (weak, 4, STATUS_ACCESS_DENIED, 0xA5A5_A5A5),
            (0xABC, 4, STATUS_INVALID_HANDLE, 0xA5A5_A5A5),
        ] {
            p.space.wr(scratch, &[0xA5; 8]).unwrap();
            assert_eq!(call(p, &mut t, [handle, 35, scratch, length, 0]), status);
            assert_eq!(p.space.u32(scratch).unwrap(), count, "{arch}");
            assert_eq!(p.space.u32(scratch + 4).unwrap(), 0xA5A5_A5A5);
        }
    }
}

#[test]
fn thread_cycle_time_counts_while_the_thread_runs() {
    use rax_core::timing::{ClockMode, TimingContext};
    let clock = std::sync::Arc::new(TimingContext::with_mode(ClockMode::Retired));
    let _clock = clock.enter();
    let (mut process, mut t, scratch) = setup(WinArch::X64);
    let p = process.state_mut();
    let query = |p: &mut Proc, t: &mut Thread, handle| {
        assert_eq!(call(p, t, [handle, 23, scratch, 16, 0]), 0);
        (
            p.space.u64(scratch).unwrap(),
            p.space.u64(scratch + 8).unwrap(),
        )
    };
    assert_eq!(query(p, &mut t, u64::MAX - 1), (0, 0));

    // Another thread executes 100 instructions of `jmp $`.
    let code =
        p.vm.allocate(
            None,
            4096,
            mem::RESERVE | mem::COMMIT,
            prot::EXECUTE_READWRITE,
        )
        .unwrap()
        .0;
    p.space.wr(code, &[0xEB, 0xFE]).unwrap();
    let other = thread::create(p, code, 0, 0, true).unwrap();
    let busy = p.threads.get_mut(&other).unwrap();
    busy.cpu.set_pc(code);
    let object = busy.obj;
    p.cfg = {
        let mut config = (*p.cfg).clone();
        config.slice_insns = 100;
        std::sync::Arc::new(config)
    };
    let mut scheduler = crate::scheduling::Scheduler::default();
    let cancelled = std::sync::atomic::AtomicBool::new(false);
    let _ = scheduler.run_slice(p, 1, &cancelled);
    let limited = u64::from(p.objects.open_access(object, false, 0x800).unwrap());
    assert_eq!(query(p, &mut t, limited), (100, 100));
    assert_eq!(query(p, &mut t, u64::MAX - 1), (0, 100));
}

#[test]
fn thread_name_is_empty_until_set_and_reports_the_needed_length() {
    for arch in [WinArch::X64, WinArch::Arm64] {
        let (mut process, mut t, scratch) = setup(arch);
        let p = process.state_mut();
        let current = arch.ptr(u64::MAX - 1);
        let (input, text, out, ret) = (scratch, scratch + 32, scratch + 128, scratch + 256);
        let record = |bytes: u16, at: u64| {
            let mut record = [0; 16];
            record[..2].copy_from_slice(&bytes.to_le_bytes());
            record[2..4].copy_from_slice(&bytes.to_le_bytes());
            record[8..].copy_from_slice(&at.to_le_bytes());
            record
        };
        assert_eq!(call(p, &mut t, [current, 38, out, 16, ret]), 0);
        assert_eq!(p.space.bytes(out, 16).unwrap(), record(0, out + 16));
        assert_eq!(p.space.u32(ret).unwrap(), 16);

        select(p, arch, "NtSetInformationThread");
        p.space.wr(input, &record(4, text)).unwrap();
        p.space.wr(text, b"a\0b\0").unwrap();
        assert_eq!(call(p, &mut t, [current, 38, input, 16, 0]), 0);
        let status = call(p, &mut t, [current, 38, input, 8, 0]);
        assert_eq!(status, STATUS_INFO_LENGTH_MISMATCH);

        select(p, arch, "NtQueryInformationThread");
        let status = call(p, &mut t, [current, 38, out, 19, ret]);
        assert_eq!(status, STATUS_BUFFER_TOO_SMALL);
        assert_eq!(p.space.u32(ret).unwrap(), 20);
        assert_eq!(call(p, &mut t, [current, 38, out, 64, ret]), 0);
        assert_eq!(p.space.bytes(out, 16).unwrap(), record(4, out + 16));
        assert_eq!(p.space.bytes(out + 16, 4).unwrap(), b"a\0b\0");
    }
}

#[test]
fn thread_hide_from_debugger_is_checked_set_and_read_back() {
    for arch in WinArch::ALL {
        let (mut process, mut t, scratch) = setup(arch);
        let p = process.state_mut();
        let current = arch.ptr(u64::MAX - 1);
        let object = p.objects.create(Object::Event {
            manual: true,
            signaled: 0,
        });
        let event = u64::from(p.objects.open_access(object, false, u32::MAX).unwrap());
        let weak = u64::from(p.objects.open_access(t.obj, false, 0x40).unwrap());
        let strong = u64::from(p.objects.open_access(t.obj, false, 0x60).unwrap());

        select(p, arch, "NtSetInformationThread");
        for (handle, length, status) in [
            (current, 1, STATUS_INFO_LENGTH_MISMATCH),
            (current, 4, STATUS_INFO_LENGTH_MISMATCH),
            (0xABC, 0, STATUS_INVALID_HANDLE),
            (arch.ptr(u64::MAX), 0, STATUS_OBJECT_TYPE_MISMATCH),
            (event, 0, STATUS_OBJECT_TYPE_MISMATCH),
            (weak, 0, STATUS_ACCESS_DENIED),
        ] {
            assert_eq!(set(p, &mut t, handle, scratch, length), status, "{arch}");
        }
        let mut hidden = |p: &mut Proc, t: &mut Thread| {
            select(p, arch, "NtQueryInformationThread");
            p.space.wr(scratch, &[0xA5; 2]).unwrap();
            assert_eq!(call(p, t, [weak, 17, scratch, 1, 0]), 0);
            select(p, arch, "NtSetInformationThread");
            p.space.bytes(scratch, 2).unwrap()
        };
        assert_eq!(hidden(p, &mut t), [0, 0xA5], "{arch}");
        assert_eq!(set(p, &mut t, strong, 0, 0), 0, "{arch}");
        assert_eq!(hidden(p, &mut t), [1, 0xA5], "{arch}");
        assert_eq!(set(p, &mut t, current, 0, 0), 0, "{arch}");
        assert_eq!(hidden(p, &mut t), [1, 0xA5], "{arch}");
    }
}
