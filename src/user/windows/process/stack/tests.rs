use super::*;
use crate::user::windows::arch::WinArch;
use crate::user::windows::hle::{ApiResult, Ctx, Flow, Item};
use crate::user::windows::memory::{AllocKind, mem};
use crate::user::windows::process::{WindowsConfig, WindowsProcess};

fn process(arch: WinArch) -> WindowsProcess {
    let bytes = match arch {
        WinArch::X86 => {
            include_bytes!("../../../../../tests/fixtures/user/windows/bin/x86/smoke.exe")
                .as_slice()
        }
        WinArch::X64 => {
            include_bytes!("../../../../../tests/fixtures/user/windows/bin/x64/smoke.exe")
                .as_slice()
        }
        WinArch::Arm64 => {
            include_bytes!("../../../../../tests/fixtures/user/windows/bin/arm64/smoke.exe")
                .as_slice()
        }
    };
    let mut config = WindowsConfig::new("stack-test.exe", Vec::new());
    config.seed = Some(1);
    config.arena_bytes = 64 << 20;
    WindowsProcess::spawn_image(config, bytes.to_vec()).unwrap()
}

fn stack(p: &mut Proc, t: &mut Thread) {
    let base =
        p.vm.reserve(
            None,
            0x1_0000,
            prot::READWRITE,
            AllocKind::Private,
            false,
            None,
        )
        .unwrap();
    t.stack_alloc = base;
    t.stack_base = base + 0x1_0000;
    t.stack_limit = t.stack_base - PAGE_SIZE;
    p.vm.commit(t.stack_limit, PAGE_SIZE, prot::READWRITE)
        .unwrap();
    p.vm.commit(
        t.stack_limit - PAGE_SIZE,
        PAGE_SIZE,
        prot::READWRITE | prot::GUARD,
    )
    .unwrap();
    p.space
        .wptr(
            t.teb + offsets(p.arch).teb_stack_limit,
            p.arch.ptr_size(),
            t.stack_limit,
        )
        .unwrap();
}

#[test]
fn x64_compiler_probe_grows_stack_without_allocating_a_caller_frame() {
    let mut process = process(WinArch::X64);
    let p = process.state_mut();
    let mut t = p.threads.pop_first().unwrap().1;
    stack(p, &mut t);
    let api = crate::user::windows::dll::find("ntdll.dll")
        .unwrap()
        .exports
        .iter()
        .flat_map(|table| table.iter())
        .find_map(|export| match &export.item {
            Item::Func(api) if api.name == "__chkstk" => Some(api),
            _ => None,
        })
        .unwrap();
    let bottom = t.stack_alloc;
    let top = t.stack_base;
    let entry_sp = top - 8;
    let (entry_pc, ret_addr) = (0x1234, 0x5678);
    let invoke = |p: &mut Proc, t: &mut Thread, entry_sp, size| -> ApiResult {
        t.cpu.set_sp(entry_sp);
        t.cpu.set_pc(entry_pc);
        t.cpu.set_gpr(0, size);
        (api.imp)(&mut Ctx {
            p,
            t,
            api,
            entry_pc,
            entry_sp,
            ret_addr,
            cursor: entry_sp,
        })
    };
    t.cpu.set_gpr(1, 0x1234_5678);
    t.cpu.set_gpr(10, 0xabcd_1234);
    t.cpu.set_gpr(11, 0x8765_4321);
    let size = 3 * PAGE_SIZE - 1;
    assert!(matches!(invoke(p, &mut t, entry_sp, size), Ok(Flow::Done)));
    assert_eq!(t.stack_limit, top - 3 * PAGE_SIZE);
    assert_eq!(t.cpu.sp(), top);
    assert_eq!(t.cpu.pc(), ret_addr);
    for (register, expected) in [
        (0, size),
        (1, 0x1234_5678),
        (10, 0xabcd_1234),
        (11, 0x8765_4321),
    ] {
        assert_eq!(t.cpu.gpr(register), expected);
    }
    let frontier = t.stack_limit;
    assert!(matches!(invoke(p, &mut t, frontier, 0), Ok(Flow::Done)));
    assert_eq!(t.stack_limit, frontier - PAGE_SIZE);
    assert_eq!(t.cpu.sp(), frontier + 8);
    match invoke(p, &mut t, entry_sp, u64::MAX) {
        Err(ApiErr::Raise(rec)) => {
            assert_eq!(rec.code, STATUS_STACK_OVERFLOW);
            assert_eq!(rec.params, [0, bottom + PAGE_SIZE]);
        }
        Ok(_) => panic!("stack probe returned after exhaustion"),
        Err(other) => panic!("expected stack overflow, got {other:?}"),
    }
    assert_eq!(t.cpu.sp(), entry_sp);
    assert_eq!(p.vm.query(bottom).unwrap().state, mem::RESERVE);
}

#[test]
fn guard_growth_publishes_exact_frontier_and_preserves_hard_bottom_all_abis() {
    for arch in WinArch::ALL {
        let mut process = process(arch);
        let p = process.state_mut();
        let tid = *p.threads.keys().next().unwrap();
        let mut t = p.threads.remove(&tid).unwrap();
        stack(p, &mut t);
        let mut count = 0;
        loop {
            let old = t.stack_limit;
            let guard = old - PAGE_SIZE;
            assert!(p.vm.take_guard(guard));
            match grow(p, &mut t, guard).unwrap() {
                Growth::Grown => {
                    count += 1;
                    assert_eq!(t.stack_limit, old - PAGE_SIZE);
                    assert_eq!(
                        p.space
                            .ptr(t.teb + offsets(arch).teb_stack_limit, arch.ptr_size())
                            .unwrap(),
                        t.stack_limit
                    );
                    assert_eq!(p.vm.query(t.stack_limit).unwrap().protect, prot::READWRITE);
                    assert_ne!(
                        p.vm.query(t.stack_limit - PAGE_SIZE).unwrap().protect & prot::GUARD,
                        0
                    );
                }
                Growth::Overflow => {
                    assert_eq!(t.stack_limit, guard);
                    assert_eq!(t.stack_limit, t.stack_alloc + PAGE_SIZE);
                    assert_eq!(
                        p.space
                            .ptr(t.teb + offsets(arch).teb_stack_limit, arch.ptr_size())
                            .unwrap(),
                        guard,
                    );
                    // The consumed page supports exception records without a
                    // second guard consumption; the reserved bottom stays denied.
                    prepare(p, &mut t, guard, PAGE_SIZE).unwrap();
                    let bottom = t.stack_alloc;
                    assert!(prepare(p, &mut t, bottom, PAGE_SIZE).is_err());
                    break;
                }
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(count, 13);
        assert_eq!(p.vm.query(t.stack_alloc).unwrap().state, mem::RESERVE);
    }
}

#[test]
fn checked_personality_stack_preparation_grows_before_writes_all_abis() {
    for arch in WinArch::ALL {
        let mut process = process(arch);
        let p = process.state_mut();
        let tid = *p.threads.keys().next().unwrap();
        let mut t = p.threads.remove(&tid).unwrap();
        stack(p, &mut t);
        let address = t.stack_base - 4 * PAGE_SIZE;
        prepare(p, &mut t, address, 4 * PAGE_SIZE).unwrap();
        assert_eq!(t.stack_limit, address);
        assert!(
            p.space
                .write(address, &vec![0xA5; (4 * PAGE_SIZE) as usize])
                .is_ok()
        );
    }
}

#[test]
fn stack_growth_preserves_the_installed_stack_guarantee_all_abis() {
    for arch in WinArch::ALL {
        let mut process = process(arch);
        let p = process.state_mut();
        let tid = *p.threads.keys().next().unwrap();
        let mut t = p.threads.remove(&tid).unwrap();
        stack(p, &mut t);
        let guard_protect = prot::READWRITE | prot::GUARD;
        let guarantee_pages = 5;
        let guard_start = t.stack_limit - guarantee_pages * PAGE_SIZE;
        p.vm.commit(guard_start, guarantee_pages * PAGE_SIZE, guard_protect)
            .unwrap();

        let original_limit = t.stack_limit;
        let target = original_limit - 3 * PAGE_SIZE;
        prepare(p, &mut t, target, PAGE_SIZE).unwrap();
        assert_eq!(t.stack_limit, target);
        let region = p.vm.query(target - guarantee_pages * PAGE_SIZE).unwrap();
        assert_eq!(region.protect, guard_protect);
        assert_eq!(region.size, guarantee_pages * PAGE_SIZE);
        let writable = p.vm.query(target).unwrap();
        assert_eq!(writable.protect, prot::READWRITE);
        assert_eq!(writable.size, 4 * PAGE_SIZE);

        let last_guard = t.stack_alloc + PAGE_SIZE;
        let last_limit = last_guard + guarantee_pages * PAGE_SIZE;
        prepare(p, &mut t, last_limit, PAGE_SIZE).unwrap();
        let region = p.vm.query(last_guard).unwrap();
        assert_eq!(region.protect, guard_protect);
        assert_eq!(region.size, guarantee_pages * PAGE_SIZE);
        let guard = last_limit - PAGE_SIZE;
        assert_eq!(
            prepare(p, &mut t, guard, PAGE_SIZE),
            Err(StackFault::Overflow(guard))
        );
        assert_eq!(p.vm.query(t.stack_alloc).unwrap().state, mem::RESERVE);
    }
}

#[test]
fn protected_teb_and_nonstack_guards_do_not_publish_growth_all_abis() {
    for arch in WinArch::ALL {
        let mut process = process(arch);
        let p = process.state_mut();
        let tid = *p.threads.keys().next().unwrap();
        let mut t = p.threads.remove(&tid).unwrap();
        stack(p, &mut t);
        let original = t.stack_limit;
        let guard = original - PAGE_SIZE;
        let lower = p.vm.query(guard - PAGE_SIZE).unwrap();
        p.vm.protect(t.teb, PAGE_SIZE, prot::READONLY).unwrap();
        assert!(p.vm.take_guard(guard));
        assert!(grow(p, &mut t, guard).is_err());
        assert_eq!(t.stack_limit, original);
        assert_eq!(p.vm.query(guard - PAGE_SIZE).unwrap(), lower);
        assert_eq!(
            grow(p, &mut t, guard + 2 * PAGE_SIZE).unwrap(),
            Growth::NotStack
        );
    }
}
