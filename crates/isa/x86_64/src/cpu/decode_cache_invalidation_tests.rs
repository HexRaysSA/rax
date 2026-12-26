use super::*;
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

fn test_vcpu_with_mem() -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    let mem = Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
    (X86_64Vcpu::new(0, mem.clone()), mem)
}

fn test_vcpu() -> X86_64Vcpu {
    test_vcpu_with_mem().0
}

// Regression for issue #77: the decode-cache validity sentinel is bytes_len
// (a real-mode instruction may legitimately be cached at RIP 0), but the
// self-modifying-code / breakpoint invalidation paths used to require
// entry.rip != 0 — so a cached decode for RIP 0 was never cleared when its
// page was written, letting stale bytes keep executing at offset 0.
#[test]
fn invalidate_code_page_clears_rip0_entry() {
    let mut vcpu = test_vcpu();

    // Seed a valid (bytes_len != 0) cached decode for RIP 0 on page 0.
    let idx = X86_64Vcpu::decode_cache_index(0);
    vcpu.decode_cache[idx].rip = 0;
    vcpu.decode_cache[idx].bytes_len = 4;
    vcpu.decode_cache[idx].mode_tag = 0;

    let last = X86_64Vcpu::decode_cache_index(0xfff);
    vcpu.decode_cache[last].rip = 0xfff;
    vcpu.decode_cache[last].bytes_len = 1;
    // A different page in the same bank survives the scan.
    let other_idx = X86_64Vcpu::decode_cache_index(0x8100);
    assert_eq!(
        other_idx / DECODE_PAGE_BANK_SIZE,
        idx / DECODE_PAGE_BANK_SIZE
    );
    assert_ne!(
        other_idx, idx,
        "test addresses must use distinct cache indices"
    );
    vcpu.decode_cache[other_idx].rip = 0x8100;
    vcpu.decode_cache[other_idx].bytes_len = 4;
    vcpu.decode_cache[other_idx].mode_tag = 0;

    // A write anywhere on page 0 must invalidate the RIP-0 entry.
    vcpu.invalidate_code_page(0);

    assert_eq!(vcpu.decode_cache[last].bytes_len, 0);
    assert_eq!(
        vcpu.decode_cache[idx].bytes_len, 0,
        "a cached decode for RIP 0 must be invalidated when its page is written",
    );
    assert_eq!(
        vcpu.decode_cache[other_idx].bytes_len, 4,
        "an entry on a different page must survive a page-0 invalidation",
    );
}

#[test]
fn decode_cache_hit_refetches_current_guest_bytes() {
    let (mut vcpu, mem) = test_vcpu_with_mem();
    vcpu.sregs.efer = 1 << 10;
    vcpu.sregs.cs.l = true;

    // MOV EAX,1. This fills the decode cache for RIP 0.
    mem.write_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00], GuestAddress(0))
        .unwrap();
    assert!(vcpu.step().unwrap().is_none());
    assert_eq!(vcpu.regs.rax, 1);
    assert_ne!(
        vcpu.decode_cache[X86_64Vcpu::decode_cache_index(0)].bytes_len,
        0,
        "first execution should fill the RIP 0 decode-cache entry",
    );

    // Rewrite guest RAM directly, bypassing MMU write journaling. A key-only
    // cache hit would keep executing the stale immediate from cached bytes.
    mem.write_slice(&[0xB8, 0x02, 0x00, 0x00, 0x00], GuestAddress(0))
        .unwrap();
    vcpu.regs.rip = 0;
    vcpu.regs.rax = 0;

    assert!(vcpu.step().unwrap().is_none());
    assert_eq!(
        vcpu.regs.rax, 2,
        "decode-cache hit must validate against the current fetched bytes",
    );
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn ineligible_jit_memo_tracks_exact_lift_window_after_smc() {
    let (mut vcpu, mem) = test_vcpu_with_mem();
    let head = 0x2800;
    let key = (head, vcpu.jit_mode_tag());
    let original = vcpu.jit_code_snapshot(head);
    assert_eq!(original.len(), JIT_LIFT_WINDOW);
    vcpu.jit_ineligible.insert(key, original);

    // Clean memos are O(1): without an SMC invalidation, even a direct test
    // mutation beyond the former 16-byte fingerprint is not re-read.
    mem.write_slice(&[0xA5], GuestAddress(head + 32)).unwrap();
    assert!(vcpu.jit_ineligible_unchanged(key));

    // Once the page is invalidated, the exact snapshot observes that suffix
    // edit and removes the stale verdict so the head can be re-lifted.
    vcpu.invalidate_code_page(head & !0xFFF);
    assert!(vcpu.jit_ineligible_dirty.contains(&key));
    assert!(!vcpu.jit_ineligible_unchanged(key));
    assert!(!vcpu.jit_ineligible.contains_key(&key));
    assert!(!vcpu.jit_ineligible_dirty.contains(&key));

    // A same-page write before `head` (outside [head, head + JIT_LIFT_WINDOW))
    // dirties the conservative page-level candidate but retains it after one
    // exact comparison.
    let unchanged_snapshot = vcpu.jit_code_snapshot(head);
    vcpu.jit_ineligible.insert(key, unchanged_snapshot);
    mem.write_slice(&[0x5A], GuestAddress(0x2100)).unwrap();
    vcpu.invalidate_code_page(head & !0xFFF);
    assert!(vcpu.jit_ineligible_dirty.contains(&key));
    assert!(vcpu.jit_ineligible_unchanged(key));
    assert!(vcpu.jit_ineligible.contains_key(&key));
    assert!(!vcpu.jit_ineligible_dirty.contains(&key));

    // A head in the second page overlaps P+1; invalidating P+1 must compare
    // and reject a snapshot changed across that boundary.
    vcpu.jit_ineligible.clear();
    vcpu.jit_ineligible_dirty.clear();
    let crossing_head = 0x2F00;
    let crossing_key = (crossing_head, vcpu.jit_mode_tag());
    let crossing_snapshot = vcpu.jit_code_snapshot(crossing_head);
    vcpu.jit_ineligible.insert(crossing_key, crossing_snapshot);
    mem.write_slice(&[0x3C], GuestAddress(0x3010)).unwrap();
    vcpu.invalidate_code_page(0x3000);
    assert!(vcpu.jit_ineligible_dirty.contains(&crossing_key));
    assert!(!vcpu.jit_ineligible_unchanged(crossing_key));
    assert!(!vcpu.jit_ineligible.contains_key(&crossing_key));
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn auto_promoted_closed_loop_exits_at_each_backedge() {
    let (mut vcpu, mem) = test_vcpu_with_mem();
    // inc eax; jmp 0. The CFG has no terminal frontier; its self-edge is the
    // only safe point at which an auto-promoted native slice can return.
    mem.write_slice(&[0xFF, 0xC0, 0xEB, 0xFC], GuestAddress(0))
        .unwrap();
    vcpu.sregs.efer = 1 << 10;
    vcpu.sregs.cs.l = true;
    vcpu.regs.rip = 0;
    vcpu.regs.rax = 41;
    vcpu.regs.rflags = 2;

    // Compilation without yielding edges finds no other way out of the loop
    // and yields on them all the same, so the region returns.
    let region = vcpu.jit_compile_region().unwrap().expect("closed loop");
    vcpu.jit_run_region(&region);
    assert_eq!((vcpu.regs.rax, vcpu.regs.rip), (42, 0));

    vcpu.jit_hot.insert(0, JIT_HOT_THRESHOLD - 1);
    vcpu.jit_sample_backedge(2);

    assert_eq!(vcpu.jit_region_count(), 1);
    // An x86-64 host runs the new region at once. On an AArch64 host the run
    // loop enters it from the cache.
    let passes = u64::from(cfg!(target_arch = "x86_64"));
    assert_eq!(vcpu.regs.rax, 42 + passes);
    assert_eq!(
        vcpu.regs.rip, 0,
        "the synthesized backedge exit must resume at the loop head"
    );
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
#[test]
fn jit_verifier_replays_a_region_that_exits_at_its_entry_pc() {
    let (mut vcpu, mem) = test_vcpu_with_mem();
    // inc eax; jmp 0. Yielding compilation turns the backward edge into an
    // exit at RIP=0, equal to the region's entry. The verifier must replay
    // the increment and jump instead of treating the initial RIP match as
    // completion.
    mem.write_slice(&[0xFF, 0xC0, 0xEB, 0xFC], GuestAddress(0))
        .unwrap();
    vcpu.sregs.efer = 1 << 10;
    vcpu.sregs.cs.l = true;
    vcpu.regs.rip = 0;
    vcpu.regs.rax = 41;
    vcpu.regs.rflags = 2;

    let region = vcpu
        .jit_compile_region_with_edge_exits(true)
        .unwrap()
        .expect("yielded closed loop must be JIT eligible");
    vcpu.jit_run_region_verified(&region);

    assert_eq!(vcpu.regs.rax, 42);
    assert_eq!(vcpu.regs.rip, 0);
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
#[test]
fn jit_verifier_ignores_forward_arrival_at_an_internal_backedge_target() {
    let (mut vcpu, mem) = test_vcpu_with_mem();
    // jmp body; hlt; nop; body: inc eax; jmp body. The yielded native
    // slice exits at PC=4 only after the jump at PC=6. Interpreter replay
    // first reaches PC=4 through the forward entry edge and must not stop
    // there.
    mem.write_slice(
        &[0xEB, 0x02, 0xF4, 0x90, 0xFF, 0xC0, 0xEB, 0xFC],
        GuestAddress(0),
    )
    .unwrap();
    vcpu.sregs.efer = 1 << 10;
    vcpu.sregs.cs.l = true;
    vcpu.regs.rip = 0;
    vcpu.regs.rax = 41;
    vcpu.regs.rflags = 2;

    let region = vcpu
        .jit_compile_region_with_edge_exits(true)
        .unwrap()
        .expect("internal-target loop must be JIT eligible");
    assert_eq!(region.yielded_backward_exit_pcs, vec![4]);
    vcpu.jit_run_region_verified(&region);

    assert_eq!(vcpu.regs.rax, 42);
    assert_eq!(vcpu.regs.rip, 4);
}
