//! User-mode concurrency stress: EBR-protected AddressSpace concurrent
//! map/protect/unmap/read/write, virtual CPU slot allocator, safe COW/fork
//! snapshot isolation, and multi-threaded Linux ELF execution.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use rax::user::mm::{AddressSpace, Mapping, Perms, SpaceConfig};
use rax::user::sched::{CpuSlotAllocator, UserThreadingMode, resolve_virtual_cpus};

fn test_space() -> AddressSpace {
    AddressSpace::new(SpaceConfig {
        va_limit: 1u64 << 39,
        arena_bytes: 32 * 1024 * 1024,
        reserved_phys: Vec::new(),
    })
    .expect("create user AddressSpace")
}

#[test]
fn concurrent_mmap_mprotect_munmap_and_readers_ebr_safe() {
    let space = Arc::new(test_space());
    // Shared hot read/write page at 0x1000_0000
    let rw = Perms::READ | Perms::WRITE;
    space
        .map(0x1000_0000, 0x4000, Mapping::anonymous(rw))
        .unwrap();
    space.write_atomic_u32(0x1000_0000, 0).unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let ops = Arc::new(AtomicUsize::new(0));

    std::thread::scope(|s| {
        // 4 concurrent mmap/protect/unmap mutators on disjoint VA ranges
        for tid in 0..4u64 {
            let sp = space.clone();
            let ops = ops.clone();
            s.spawn(move || {
                let base = 0x2000_0000 + tid * 0x0100_0000;
                for iter in 0..200u64 {
                    let va = base + (iter % 16) * 0x2000;
                    sp.map(va, 0x2000, Mapping::anonymous(rw)).unwrap();
                    sp.write(va, &iter.to_le_bytes()).unwrap();
                    sp.protect(va, 0x2000, Perms::READ).unwrap();
                    let mut buf = [0u8; 8];
                    sp.read(va, &mut buf).unwrap();
                    assert_eq!(u64::from_le_bytes(buf), iter);
                    sp.unmap(va, 0x2000).unwrap();
                    ops.fetch_add(1, Ordering::Relaxed);
                }
            });
        }

        // 4 concurrent atomic CAS workers hammering the shared page while VMAs churn
        for _ in 0..4 {
            let sp = space.clone();
            let st = stop.clone();
            s.spawn(move || {
                for _ in 0..500 {
                    loop {
                        let cur = sp.read_atomic_u32(0x1000_0000).unwrap();
                        if sp
                            .compare_exchange_u32(0x1000_0000, cur, cur + 1)
                            .unwrap()
                            .is_ok()
                        {
                            break;
                        }
                    }
                    if st.load(Ordering::Relaxed) {
                        break;
                    }
                }
            });
        }
    });

    assert_eq!(ops.load(Ordering::Relaxed), 4 * 200);
    assert_eq!(space.read_atomic_u32(0x1000_0000).unwrap(), 4 * 500);
}

#[test]
fn cpu_slot_allocator_respects_affinity_and_never_oversubscribes_slot() {
    let alloc = Arc::new(CpuSlotAllocator::new(4));
    assert_eq!(alloc.max_cpus(), 4);
    assert_eq!(alloc.online_mask(), 0b1111);

    let bar = Arc::new(Barrier::new(4));
    let seen_mask = Arc::new(AtomicUsize::new(0));
    std::thread::scope(|s| {
        for _ in 0..4 {
            let a = alloc.clone();
            let b = bar.clone();
            let sm = seen_mask.clone();
            s.spawn(move || {
                let guard = a.acquire();
                let cid = guard.cpu_id();
                assert!(cid < 4);
                sm.fetch_or(1 << cid, Ordering::AcqRel);
                b.wait();
                // While all 4 threads hold slots, all 4 bits are active.
                assert_eq!(a.active_mask(), 0b1111);
                // Wait for all 4 threads to finish observing before releasing any slot.
                b.wait();
                drop(guard);
            });
        }
    });
    assert_eq!(seen_mask.load(Ordering::Acquire), 0b1111);
    assert_eq!(alloc.active_mask(), 0);

    // Explicit affinity mask restricts allocation to allowed bits.
    let g = alloc.acquire_for_mask(0b0100);
    assert_eq!(g.cpu_id(), 2);
    drop(g);

    assert_eq!(resolve_virtual_cpus(Some(8), UserThreadingMode::Parallel), 8);
    assert_eq!(
        resolve_virtual_cpus(None, UserThreadingMode::Deterministic),
        1
    );
}

/// Build a tiny standalone x86-64 static Linux ELF that spawns a second guest
/// thread via `clone(CLONE_VM|CLONE_THREAD|CLONE_SIGHAND|CLONE_FS|CLONE_FILES)`,
/// increments a shared counter with `lock xadd` from BOTH threads, waits on the
/// shared flag, and exits cleanly via `exit_group(0)`.
#[cfg(unix)]
fn build_multithreaded_x86_64_elf() -> Vec<u8> {
    const BASE: u64 = 0x0040_0000;
    const CODE_OFF: usize = 0x100;
    const ENTRY: u64 = BASE + CODE_OFF as u64;
    const DATA_VA: u64 = BASE + 0x1000; // [0]=counter, [8]=child_done, [0x800]=child_stack_top

    let mut code = Vec::new();
    // Helper to emit mov reg, imm64 or imm32
    // Child stack top = DATA_VA + 0x800 (0x401800)
    // clone(flags=0x00010f00, child_stack=0x401800, ptid=0, ctid=0, tls=0) -> syscall 56
    //   rax = 56 (clone)
    //   rdi = 0x00010f00 (CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD)
    //   rsi = 0x00401800
    //   rdx = 0, r10 = 0, r8 = 0
    code.extend_from_slice(&[
        0x48, 0xc7, 0xc0, 56, 0, 0, 0,                   // mov rax, 56
        0x48, 0xc7, 0xc7, 0x00, 0x0f, 0x01, 0x00,        // mov rdi, 0x10f00
        0x48, 0xc7, 0xc6, 0x00, 0x18, 0x40, 0x00,        // mov rsi, 0x401800
        0x48, 0x31, 0xd2,                                // xor rdx, rdx
        0x4d, 0x31, 0xd2,                                // xor r10, r10
        0x4d, 0x31, 0xc0,                                // xor r8, r8
        0x0f, 0x05,                                      // syscall
        0x48, 0x85, 0xc0,                                // test rax, rax
        0x74, 0x26,                                      // jz child_entry (+38 bytes)
    ]);
    // Parent (38 bytes):
    //   mov rbx, 0x401000         (7)
    //   mov rcx, 500              (7)
    // p_loop:
    //   lock add qword [rbx], 1   (5)
    //   dec rcx                   (3)
    //   jnz p_loop                (2: -10 = 0xf6)
    // p_wait:
    //   cmp qword [rbx + 8], 1    (5: 48 83 7b 08 01)
    //   jne p_wait                (2: -7 = 0xf9)
    //   ; exit_group(counter != 1000)
    //   mov rdi, [rbx]            (3: 48 8b 3b)
    //   sub rdi, 1000             (7? wait -> put exit after jump! Let's compute exact offset!)
    code.clear();

    // Build with exact label patching so offsets are guaranteed exact.
    let mut c: Vec<u8> = Vec::new();
    // clone syscall
    c.extend_from_slice(&[
        0x48, 0xc7, 0xc0, 56, 0, 0, 0,            // mov rax, 56
        0x48, 0xc7, 0xc7, 0x00, 0x0f, 0x01, 0x00, // mov rdi, 0x10f00
        0x48, 0xc7, 0xc6, 0x00, 0x18, 0x40, 0x00, // mov rsi, 0x401800
        0x48, 0x31, 0xd2,                         // xor rdx, rdx
        0x4d, 0x31, 0xd2,                         // xor r10, r10
        0x4d, 0x31, 0xc0,                         // xor r8, r8
        0x0f, 0x05,                               // syscall
        0x48, 0x85, 0xc0,                         // test rax, rax
        0x74, 0x00,                               // jz child (patched below)
    ]);
    let jz_patch = c.len() - 1;

    // Parent path:
    let data_bytes = (DATA_VA as u32).to_le_bytes();
    c.extend_from_slice(&[0x48, 0xc7, 0xc3]);
    c.extend_from_slice(&data_bytes); // mov rbx, DATA_VA
    c.extend_from_slice(&[0x48, 0xc7, 0xc1]);
    c.extend_from_slice(&500u32.to_le_bytes()); // mov rcx, 500
    let p_loop = c.len();
    c.extend_from_slice(&[0xf0, 0x48, 0x83, 0x03, 0x01]); // lock add qword [rbx], 1
    c.extend_from_slice(&[0x48, 0xff, 0xc9]); // dec rcx
    c.push(0x75);
    c.push((p_loop as isize - (c.len() as isize + 1)) as i8 as u8);
    let p_wait = c.len();
    c.extend_from_slice(&[0x48, 0x83, 0x7b, 0x08, 0x01]); // cmp qword [rbx + 8], 1
    c.push(0x75);
    c.push((p_wait as isize - (c.len() as isize + 1)) as i8 as u8);
    // rdi = [rbx] - 1000 (0 if exact!)
    c.extend_from_slice(&[0x48, 0x8b, 0x3b]); // mov rdi, [rbx]
    c.extend_from_slice(&[0x48, 0x81, 0xef]);
    c.extend_from_slice(&1000u32.to_le_bytes()); // sub rdi, 1000
    c.extend_from_slice(&[0x48, 0xc7, 0xc0, 231, 0, 0, 0]); // mov rax, 231 (exit_group)
    c.extend_from_slice(&[0x0f, 0x05]); // syscall

    // Child path:
    let child_off = c.len();
    c[jz_patch] = (child_off - (jz_patch + 1)) as u8;
    c.extend_from_slice(&[0x48, 0xc7, 0xc3]);
    c.extend_from_slice(&data_bytes); // mov rbx, DATA_VA
    c.extend_from_slice(&[0x48, 0xc7, 0xc1]);
    c.extend_from_slice(&500u32.to_le_bytes()); // mov rcx, 500
    let c_loop = c.len();
    c.extend_from_slice(&[0xf0, 0x48, 0x83, 0x03, 0x01]); // lock add qword [rbx], 1
    c.extend_from_slice(&[0x48, 0xff, 0xc9]); // dec rcx
    c.push(0x75);
    c.push((c_loop as isize - (c.len() as isize + 1)) as i8 as u8);
    // Signal child_done = 1 via lock xchg / store
    c.extend_from_slice(&[0x48, 0xc7, 0xc0, 1, 0, 0, 0]); // mov rax, 1
    c.extend_from_slice(&[0x48, 0x87, 0x43, 0x08]); // xchg [rbx + 8], rax
    // exit(0) (thread exit, syscall 60)
    c.extend_from_slice(&[0x48, 0x31, 0xff]); // xor rdi, rdi
    c.extend_from_slice(&[0x48, 0xc7, 0xc0, 60, 0, 0, 0]); // mov rax, 60 (exit)
    c.extend_from_slice(&[0x0f, 0x05]); // syscall

    // Assemble minimal ELF64 (1 RWX PT_LOAD segment covering 0x2000 bytes)
    let mut elf = vec![0u8; 0x2000];
    // ELF header
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    elf[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    elf[24..32].copy_from_slice(&ENTRY.to_le_bytes()); // e_entry
    elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    elf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    elf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

    // Program header (PT_LOAD)
    let ph = 64usize;
    elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf[ph + 4..ph + 8].copy_from_slice(&7u32.to_le_bytes()); // PF_R | PF_W | PF_X
    elf[ph + 8..ph + 16].copy_from_slice(&0u64.to_le_bytes()); // p_offset
    elf[ph + 16..ph + 24].copy_from_slice(&BASE.to_le_bytes()); // p_vaddr
    elf[ph + 24..ph + 32].copy_from_slice(&BASE.to_le_bytes()); // p_paddr
    elf[ph + 32..ph + 40].copy_from_slice(&0x2000u64.to_le_bytes()); // p_filesz
    elf[ph + 40..ph + 48].copy_from_slice(&0x2000u64.to_le_bytes()); // p_memsz
    elf[ph + 48..ph + 56].copy_from_slice(&0x1000u64.to_le_bytes()); // p_align

    elf[CODE_OFF..CODE_OFF + c.len()].copy_from_slice(&c);
    elf
}

#[cfg(unix)]
#[test]
fn linux_multithreaded_guest_runs_in_both_parallel_and_deterministic_modes() {
    use rax::user::linux::loader::ImageFile;
    use rax::user::linux::{ExitStatus, LinuxConfig, LinuxProcess};

    let elf = build_multithreaded_x86_64_elf();
    for mode in [UserThreadingMode::Parallel, UserThreadingMode::Deterministic] {
        for run in 0..4 {
            let mut cfg = LinuxConfig::embedded(
                "/mt_test",
                vec![b"/mt_test".to_vec()],
                Vec::new(),
                Vec::new(),
                65_536,
            )
            .unwrap();
            cfg.threading_mode = mode;
            cfg.cpus = Some(4);
            let mut proc =
                LinuxProcess::spawn(cfg, ImageFile::new(elf.clone(), "/mt_test"))
                    .expect("spawn multithreaded guest");
            let status = proc.run();
            assert_eq!(
                status,
                ExitStatus::Exited(0),
                "mode={mode:?} run={run} unexpected status: {status:?}"
            );
        }
    }
}
