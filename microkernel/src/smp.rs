//! Stackful cooperative threads pinned round-robin to RAX AArch64 vCPUs.
//! Only the boot CPU initializes BSS, drives the UART and requests shutdown.

use core::arch::{asm, naked_asm};
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::arch;

const THREADS: usize = 1024;
const ROUNDS: usize = 16;
const STACK_BYTES: usize = 16 * 1024;
const FRAME_WORDS: usize = 12;

static CPUS: AtomicUsize = AtomicUsize::new(0);
static ARRIVED: [AtomicUsize; ROUNDS + 1] = [const { AtomicUsize::new(0) }; ROUNDS + 1];
static UPDATES: AtomicUsize = AtomicUsize::new(0);
static PROGRESS: [AtomicUsize; THREADS] = [const { AtomicUsize::new(0) }; THREADS];
static VALUES: [[AtomicU64; THREADS]; 2] = [const { [const { AtomicU64::new(0) }; THREADS] }; 2];

#[unsafe(naked)]
extern "C" fn secondary() -> ! {
    // CPU_ON supplies the flat CPU index in x0. Each scheduler owns 64 KiB
    // descending from __stack_top - (index << 16), below the heap and above DTB.
    naked_asm!(
        "ldr x9, =__stack_top",
        "sub x9, x9, x0, lsl #16",
        "mov sp, x9",
        "b {worker}",
        worker = sym worker,
    )
}

pub(super) fn run() -> ! {
    let mut count = 1usize;
    loop {
        let status: u64;
        // SAFETY: RAX's PSCI CPU_ON64 preserves x1-x3 and passes x3 to
        // secondary. Its flat Aff0 ids are bounded by the u8 VM CPU count.
        unsafe {
            asm!(
                "hvc #0",
                inout("x0") 0xc400_0003u64 => status,
                in("x1") count,
                in("x2") secondary as *const (),
                in("x3") count,
                options(nostack),
            );
        }
        match status as i32 {
            0 => count += 1,
            -2 => break,               // first invalid affinity
            -3 if count == 1 => break, // single CPU without a cluster
            error => {
                println!("SMP FAIL cpu_on={} status={}", count, error);
                arch::poweroff();
            }
        }
    }
    println!(
        "SMP START cpus={} threads={} rounds={}",
        count, THREADS, ROUNDS
    );
    CPUS.store(count, Ordering::Release);
    worker(0)
}

// Save the integer AAPCS64 nonvolatile registers and return address. The
// soft-float target has no live FP/SIMD state. On first entry x0..x2 still
// contain the scheduler slot, thread slot and id. Later RETs resume a yield.
#[unsafe(naked)]
unsafe extern "C" fn switch(save: *mut usize, next: *const usize, id: usize) {
    naked_asm!(
        "stp x19, x20, [sp, #-96]!",
        "stp x21, x22, [sp, #16]",
        "stp x23, x24, [sp, #32]",
        "stp x25, x26, [sp, #48]",
        "stp x27, x28, [sp, #64]",
        "stp x29, x30, [sp, #80]",
        "mov x9, sp",
        "str x9, [x0]",
        "ldr x9, [x1]",
        "mov sp, x9",
        "ldp x21, x22, [sp, #16]",
        "ldp x23, x24, [sp, #32]",
        "ldp x25, x26, [sp, #48]",
        "ldp x27, x28, [sp, #64]",
        "ldp x29, x30, [sp, #80]",
        "ldp x19, x20, [sp], #96",
        "ret",
    )
}

extern "C" fn thread(scheduler: *const usize, slot: *mut usize, id: usize) -> ! {
    let mut value = id as u64 + 1;
    let neighbor = (id + THREADS - 1) % THREADS;
    for round in 0..ROUNDS {
        let input = VALUES[round % 2][neighbor].load(Ordering::Relaxed);
        value ^= input;
        for _ in 0..32 {
            value = value
                .rotate_left(13)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(1);
        }
        VALUES[1 - round % 2][id].store(value, Ordering::Relaxed);
        PROGRESS[id].fetch_add(1, Ordering::Relaxed);
        UPDATES.fetch_add(1, Ordering::Relaxed);

        // SAFETY: both slots live on this CPU's suspended scheduler stack.
        // Only this thread and its scheduler alternate access on the same CPU.
        // The scheduler saved its aligned frame before entering this thread.
        unsafe { switch(slot, scheduler, id) };
    }
    // A final yield must never be resumed.
    panic!("resumed completed thread");
}

fn barrier(phase: usize, count: usize) {
    // AcqRel RMWs chain all producers. A fresh counter per phase prevents
    // reuse while a slower CPU still observes the previous generation.
    let arrived = &ARRIVED[phase];
    arrived.fetch_add(1, Ordering::AcqRel);
    while arrived.load(Ordering::Acquire) != count {
        // Arm the exclusive monitor and recheck before sleeping. If a peer
        // changes the counter between LDXR and WFE its store sets our event.
        // Recheck with Rust Acquire even after an unrelated wakeup.
        // SAFETY: this is a naturally aligned, live atomic word. LDXR reads
        // the same width as the Rust RMWs. CLREX drops any remaining monitor.
        unsafe {
            asm!(
                "ldxr {seen}, [{counter}]",
                "cmp {seen}, {count}",
                "b.eq 2f",
                "wfe",
                "2: clrex",
                seen = out(reg) _,
                counter = in(reg) arrived.as_ptr(),
                count = in(reg) count,
                options(nostack),
            );
        }
    }
}

extern "C" fn worker(cpu: usize) -> ! {
    let count = loop {
        let n = CPUS.load(Ordering::Acquire);
        if n != 0 {
            break n;
        }
        core::hint::spin_loop();
    };

    let mut scheduler = 0usize;
    let mut slots = [0usize; THREADS];
    let (heap, end) = arch::heap_range();
    assert!(end as usize - heap as usize >= THREADS * STACK_BYTES);
    for id in (cpu..THREADS).step_by(count) {
        // SAFETY: the allocator is never started in this image. Each thread
        // exclusively owns one disjoint 16 KiB aligned RAM range for the VM
        // lifetime. Seed all 12 words, placing the entry address in saved LR.
        unsafe {
            let top = heap.add((id + 1) * STACK_BYTES).cast::<usize>();
            let frame = top.sub(FRAME_WORDS);
            frame.write_bytes(0, FRAME_WORDS);
            top.sub(1).write(thread as *const () as usize);
            slots[id] = frame as usize;
        }
    }
    barrier(0, count);
    for round in 0..ROUNDS {
        for id in (cpu..THREADS).step_by(count) {
            // SAFETY: slots never move or escape this worker. The target is
            // either the initialized frame above or a frame saved by yield.
            // Both stacks are 16-byte aligned and panics abort without unwind.
            unsafe { switch(&raw mut scheduler, &raw mut slots[id], id) };
        }
        barrier(round + 1, count);
    }

    if cpu != 0 {
        loop {
            // SAFETY: wait on this private scheduler stack until SYSTEM_OFF.
            unsafe { asm!("wfi", options(nostack, nomem)) };
        }
    }
    let updates = UPDATES.load(Ordering::Relaxed);
    let mut checksum = 0u64;
    for (id, progress) in PROGRESS.iter().enumerate() {
        let actual = progress.load(Ordering::Relaxed);
        if actual != ROUNDS || updates != THREADS * ROUNDS {
            println!(
                "SMP FAIL thread={} rounds={} updates={}",
                id, actual, updates
            );
            arch::poweroff();
        }
        checksum = checksum.rotate_left(7) ^ VALUES[ROUNDS % 2][id].load(Ordering::Relaxed);
    }
    // Frozen serial result from run-smp.py, also recomputed on every host run.
    if checksum != 0x03b4_5a11_f3eb_2f9e {
        println!("SMP FAIL checksum={:016x}", checksum);
        arch::poweroff();
    }
    println!("SMP DONE updates={} checksum={:016x}", updates, checksum);
    arch::poweroff()
}
