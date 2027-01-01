//! Fault-precise x86 native-JIT vector-memory helpers.

use crate::cpu::X86_64Vcpu;
use crate::linear::crossing_next;
use crate::memory::AccessType;
use rax_core::error::MemoryAccessKind;
use rax_smir::abi::x86_64::GuestRegs;
use rax_smir::abi::x86_64::{
    X86_JIT_VECTOR_CHECKED_SCRATCH_BASE, X86_JIT_VECTOR_COMPRESSED_SCRATCH_BASE,
    X86_JIT_VECTOR_LOAD_CLEAR, X86_JIT_VECTOR_LOAD_PLAIN_RAM, X86_JIT_VECTOR_MASKED_SCRATCH_BASE,
    X86_JIT_VECTOR_MASKED_WORD_SCRATCH_BASE, X86_JIT_VECTOR_MASKED_WORD_SCRATCH_LAST,
    X86_JIT_VECTOR_SCRATCH_INDEX,
};

/// Let the inline TLB serve the page of a completed access that stayed within
/// one page. The caller has checked that native code uses the table.
pub(super) fn populate_inline_tlb(vcpu: &mut X86_64Vcpu, addr: u64, size: u32, access: AccessType) {
    if (addr & 0xFFF) + u64::from(size) > 0x1000 {
        return;
    }
    let Ok(physical) = vcpu.mmu.translate(addr, access, &vcpu.sregs) else {
        return;
    };
    match access {
        AccessType::Write => vcpu.mmu.populate_jit_write_tlb(addr, physical),
        _ => vcpu.mmu.populate_jit_read_tlb(addr, physical),
    }
}

/// Record the bytes that a store replaces, in units of `unit` bytes, while a
/// verification run keeps an undo log.
fn log_old_bytes(vcpu: &mut X86_64Vcpu, addr: u64, len: usize, unit: usize) {
    if vcpu.jit_mem_log.is_none() {
        return;
    }
    let Ok(old) = vcpu.read_bytes(addr, len) else {
        vcpu.jit_mem_log = None;
        return;
    };
    for (index, chunk) in old.chunks(unit).enumerate() {
        let mut value = [0u8; 8];
        value[..chunk.len()].copy_from_slice(chunk);
        let address = crossing_next(addr, addr, (index * unit) as u64, &vcpu.sregs);
        vcpu.push_jit_mem_log((address, chunk.len() as u8, u64::from_le_bytes(value)));
        if vcpu.jit_mem_log.is_none() {
            return;
        }
    }
}

/// Forms of a store with an opmask.
#[derive(Clone, Copy)]
enum MaskedStore {
    /// Store the selected lanes. Other lanes cause no fault.
    Selected,
    /// Store as many of the lowest lanes as the opmask selects.
    Compressed,
    /// Store the selected lanes if the complete operand is writable.
    Checked,
}

/// The lowest `count` bits.
fn low_bits(count: u32) -> u64 {
    u64::MAX.checked_shr(64 - count).unwrap_or(0)
}

/// Store the lanes of `lane` bytes that `mask` selects.
///
/// Every selected byte must be plain RAM without native code. Otherwise nothing
/// is written and the result is false. The other lanes cause no translation and
/// no access.
fn masked_store(vcpu: &mut X86_64Vcpu, addr: u64, bytes: &[u8], lane: usize, mask: u64) -> bool {
    // Runs of selected lanes as byte ranges.
    let mut runs = [(0usize, 0usize); 32];
    let mut count = 0;
    let lanes = bytes.len() / lane;
    let mut next = 0;
    while next < lanes {
        let rest = mask >> next;
        if rest == 0 {
            break;
        }
        let start = next + rest.trailing_zeros() as usize;
        let selected = (mask >> start.min(63)).trailing_ones() as usize;
        let end = (start + selected).min(lanes);
        if start < end {
            runs[count] = (start * lane, end * lane);
            count += 1;
        }
        next = end.max(start) + 1;
    }
    let runs = &runs[..count];

    for &(start, end) in runs {
        if addr.checked_add(end as u64 - 1).is_none() {
            return false;
        }
        let first = vcpu.segment_linear(addr, start as u64);
        let last = vcpu.segment_linear(addr, end as u64 - 1);
        if vcpu.mmu.is_code_page(first)
            || vcpu.mmu.is_code_page(last)
            || !vcpu
                .mmu
                .write_range_is_plain_ram(first, end - start, &vcpu.sregs)
        {
            return false;
        }
    }
    for &(start, end) in runs {
        let first = vcpu.segment_linear(addr, start as u64);
        log_old_bytes(vcpu, first, end - start, lane);
    }
    runs.iter().all(|&(start, end)| {
        let first = vcpu.segment_linear(addr, start as u64);
        vcpu.write_bytes(first, &bytes[start..end]).is_ok()
    })
}

/// Read one complete vector operand before modifying an architectural ZMM slot,
/// or a 1/2/4/8/16/32/64-byte fusion operand into the reserved
/// nonarchitectural scratch. Architectural indices are 0..=31; index 32 names
/// only `GuestRegs::vector_scratch`. `flags` combines the `X86_JIT_VECTOR_LOAD`
/// flags.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_vec_load(
    state: *mut GuestRegs,
    addr: u64,
    dst_idx: u32,
    size: u32,
    flags: u32,
) -> u64 {
    let scratch = dst_idx == X86_JIT_VECTOR_SCRATCH_INDEX;
    let size_valid = if scratch {
        matches!(size, 1 | 2 | 4 | 8 | 16 | 32 | 64)
    } else {
        matches!(size, 16 | 32 | 64)
    };
    if dst_idx > X86_JIT_VECTOR_SCRATCH_INDEX || !size_valid {
        return 0;
    }
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    #[cfg(test)]
    {
        vcpu.jit_vector_calls += 1;
    }
    vcpu.sync_paging_controls_from_values(state.ac_flag != 0, state.pkru);
    let addr = vcpu.jit_normalize_linear(addr);
    let mut bytes = [0u8; 64];
    let bytes = &mut bytes[..size as usize];
    if vcpu.mmu.is_watched(addr, u64::from(size))
        || vcpu
            .check_operand_alignment(addr, bytes.len(), MemoryAccessKind::Read)
            .is_err()
    {
        return 0;
    }
    if flags & X86_JIT_VECTOR_LOAD_PLAIN_RAM != 0
        && !vcpu
            .mmu
            .read_range_is_plain_ram(addr, bytes.len(), &vcpu.sregs)
    {
        return 0;
    }
    if vcpu.mmu.read(addr, bytes, &vcpu.sregs).is_err() {
        return 0;
    }
    if state.has_read_tlb() {
        populate_inline_tlb(vcpu, addr, size, AccessType::Read);
    }

    let destination = if dst_idx == X86_JIT_VECTOR_SCRATCH_INDEX {
        &mut state.vector_scratch
    } else {
        &mut state.zmm[dst_idx as usize]
    };
    let mut value = if flags & X86_JIT_VECTOR_LOAD_CLEAR != 0 {
        [0u64; 8]
    } else {
        *destination
    };
    for (word, chunk) in value.iter_mut().zip(bytes.chunks(8)) {
        let mut word_bytes = word.to_le_bytes();
        word_bytes[..chunk.len()].copy_from_slice(chunk);
        *word = u64::from_le_bytes(word_bytes);
    }
    *destination = value;
    1
}

/// Copy source bytes from one architectural ZMM slot or the reserved
/// nonarchitectural transfer scratch, then perform the architectural guest-
/// memory commit. Architectural indices are 0..=31 and retain their
/// 4/8/16/32/64-byte
/// contract; index 32 names an unmasked `GuestRegs::vector_scratch` transfer
/// and additionally supports exact 1-/2-byte fused stores. Indices 33..=39
/// select K1..K7 and write active 2-byte lanes from scratch without reading or
/// touching inactive lanes. Every active lane is translated, permission
/// checked, and proven to be ordinary RAM before the first commit, so a
/// later active-lane fault cannot expose a partial store or repeat MMIO.
/// Indices above [`X86_JIT_VECTOR_MASKED_SCRATCH_BASE`] do the same for lanes
/// of 1, 2, 4 and 8 bytes. Indices above
/// [`X86_JIT_VECTOR_COMPRESSED_SCRATCH_BASE`] write the lowest lanes, as many
/// as the opmask selects. Indices above
/// [`X86_JIT_VECTOR_CHECKED_SCRATCH_BASE`] write the selected lanes if the
/// complete operand is writable ordinary RAM.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_vec_store(
    state: *mut GuestRegs,
    addr: u64,
    src_idx: u32,
    size: u32,
) -> u64 {
    // Lane size and opmask register of a masked store.
    let masked = match src_idx {
        0..=X86_JIT_VECTOR_SCRATCH_INDEX => None,
        index @ X86_JIT_VECTOR_MASKED_WORD_SCRATCH_BASE
            ..=X86_JIT_VECTOR_MASKED_WORD_SCRATCH_LAST => Some((
            2,
            index - X86_JIT_VECTOR_MASKED_WORD_SCRATCH_BASE,
            MaskedStore::Selected,
        )),
        index => {
            let (base, form) = if index >= X86_JIT_VECTOR_CHECKED_SCRATCH_BASE {
                (X86_JIT_VECTOR_CHECKED_SCRATCH_BASE, MaskedStore::Checked)
            } else if index >= X86_JIT_VECTOR_COMPRESSED_SCRATCH_BASE {
                (
                    X86_JIT_VECTOR_COMPRESSED_SCRATCH_BASE,
                    MaskedStore::Compressed,
                )
            } else {
                (X86_JIT_VECTOR_MASKED_SCRATCH_BASE, MaskedStore::Selected)
            };
            let selector = index.wrapping_sub(base);
            if selector >= 32 || selector % 8 == 0 {
                return 0;
            }
            Some((1 << (selector / 8), selector % 8, form))
        }
    };
    let minimum = match masked {
        Some((lane, ..)) => lane,
        None if src_idx == X86_JIT_VECTOR_SCRATCH_INDEX => 1,
        None => 4,
    };
    if !size.is_power_of_two() || size > 64 || size < minimum {
        return 0;
    }
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    #[cfg(test)]
    {
        vcpu.jit_vector_calls += 1;
    }
    vcpu.sync_paging_controls_from_values(state.ac_flag != 0, state.pkru);
    let addr = vcpu.jit_normalize_linear(addr);
    if vcpu
        .check_operand_alignment(addr, size as usize, MemoryAccessKind::Write)
        .is_err()
    {
        return 0;
    }
    let source = if src_idx >= X86_JIT_VECTOR_SCRATCH_INDEX {
        &state.vector_scratch
    } else {
        &state.zmm[src_idx as usize]
    };
    let mut bytes = [0u8; 64];
    for (chunk, word) in bytes[..size as usize].chunks_mut(8).zip(source) {
        let word = word.to_le_bytes();
        chunk.copy_from_slice(&word[..chunk.len()]);
    }

    if let Some((lane, register, form)) = masked {
        let mut mask = state.k[register as usize];
        match form {
            MaskedStore::Selected => {}
            MaskedStore::Compressed => {
                mask = low_bits((mask & low_bits(size / lane)).count_ones());
            }
            MaskedStore::Checked => {
                let is_writable =
                    vcpu.mmu
                        .write_range_is_plain_ram(addr, size as usize, &vcpu.sregs);
                if !is_writable {
                    return 0;
                }
            }
        }
        if !masked_store(vcpu, addr, &bytes[..size as usize], lane as usize, mask) {
            return 0;
        }
        // Without a selected lane, the page has to stay clean.
        if mask & low_bits(size / lane) != 0 && state.has_write_tlb() {
            populate_inline_tlb(vcpu, addr, size, AccessType::Write);
        }
        return 1;
    }

    let Some(last) = addr.checked_add(u64::from(size) - 1) else {
        return 0;
    };
    if vcpu.mmu.store_hits_own_code(addr, last, &vcpu.sregs)
        || vcpu.mmu.is_watched(addr, u64::from(size))
    {
        return 0;
    }
    log_old_bytes(vcpu, addr, size as usize, 8);

    if vcpu.write_bytes(addr, &bytes[..size as usize]).is_err() {
        return 0;
    }
    if state.has_write_tlb() {
        populate_inline_tlb(vcpu, addr, size, AccessType::Write);
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

    #[test]
    fn helpers_preserve_lane_semantics_scratch_isolation_fault_atomicity_and_store_undo() {
        let mem =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
        let mut vcpu = X86_64Vcpu::new(0, mem.clone());
        let source: Vec<u8> = (0..64).map(|byte| byte as u8 ^ 0xA5).collect();
        mem.write_slice(&source, GuestAddress(0x2000)).unwrap();

        let mut state = GuestRegs::default();
        state.ctx = (&mut vcpu as *mut X86_64Vcpu) as u64;
        state.zmm[3] = [0xDEAD_BEEF_CAFE_BABE; 8];
        assert_eq!(unsafe { rax_jit_vec_load(&mut state, 0x2000, 3, 16, 0) }, 1);
        assert_eq!(
            state.zmm[3][0],
            u64::from_le_bytes(source[0..8].try_into().unwrap())
        );
        assert_eq!(
            state.zmm[3][1],
            u64::from_le_bytes(source[8..16].try_into().unwrap())
        );
        assert_eq!(state.zmm[3][2..], [0xDEAD_BEEF_CAFE_BABE; 6]);

        state.zmm[3] = [u64::MAX; 8];
        assert_eq!(unsafe { rax_jit_vec_load(&mut state, 0x2000, 3, 32, 1) }, 1);
        for (word, chunk) in state.zmm[3][..4].iter().zip(source[..32].chunks_exact(8)) {
            assert_eq!(*word, u64::from_le_bytes(chunk.try_into().unwrap()));
        }
        assert_eq!(state.zmm[3][4..], [0; 4]);

        let architectural_before = state.zmm;
        state.vector_scratch = [0x0123_4567_89AB_CDEF; 8];
        assert_eq!(
            unsafe { rax_jit_vec_load(&mut state, 0x2000, X86_JIT_VECTOR_SCRATCH_INDEX, 16, 1,) },
            1
        );
        assert_eq!(state.zmm, architectural_before);
        assert_eq!(
            state.vector_scratch[..2],
            [
                u64::from_le_bytes(source[0..8].try_into().unwrap()),
                u64::from_le_bytes(source[8..16].try_into().unwrap()),
            ]
        );
        assert_eq!(state.vector_scratch[2..], [0; 6]);

        for size in [1, 2, 4, 8] {
            state.vector_scratch = [u64::MAX; 8];
            assert_eq!(
                unsafe {
                    rax_jit_vec_load(&mut state, 0x2000, X86_JIT_VECTOR_SCRATCH_INDEX, size, 1)
                },
                1
            );
            let mut expected = [0u8; 64];
            expected[..size as usize].copy_from_slice(&source[..size as usize]);
            let actual: Vec<_> = state
                .vector_scratch
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect();
            assert_eq!(actual, expected, "{size}-byte scratch load");
        }

        let scratch_before_fault = state.vector_scratch;
        assert_eq!(
            unsafe { rax_jit_vec_load(&mut state, 0xFFFF, X86_JIT_VECTOR_SCRATCH_INDEX, 64, 1,) },
            0
        );
        assert_eq!(
            state.vector_scratch, scratch_before_fault,
            "faulting scratch load must not commit"
        );
        let before_fault = state.zmm[3];
        assert_eq!(unsafe { rax_jit_vec_load(&mut state, 0xFFFF, 3, 64, 1) }, 0);
        assert_eq!(state.zmm[3], before_fault, "faulting load must not commit");
        assert_eq!(
            unsafe {
                rax_jit_vec_load(&mut state, 0x2000, X86_JIT_VECTOR_SCRATCH_INDEX + 1, 16, 0)
            },
            0
        );
        assert_eq!(unsafe { rax_jit_vec_load(&mut state, 0x2000, 3, 8, 0) }, 0);
        assert_eq!(
            unsafe { rax_jit_vec_load(&mut state, 0x2000, X86_JIT_VECTOR_SCRATCH_INDEX, 3, 1) },
            0
        );

        state.zmm[31] = [
            0x0706_0504_0302_0100,
            0x0F0E_0D0C_0B0A_0908,
            0x1716_1514_1312_1110,
            0x1F1E_1D1C_1B1A_1918,
            0x2726_2524_2322_2120,
            0x2F2E_2D2C_2B2A_2928,
            0x3736_3534_3332_3130,
            0x3F3E_3D3C_3B3A_3938,
        ];
        let old = vec![0xCC; 64];
        mem.write_slice(&old, GuestAddress(0x3000)).unwrap();
        assert_eq!(unsafe { rax_jit_vec_store(&mut state, 0x3000, 31, 64) }, 1);
        let mut stored = [0u8; 64];
        mem.read_slice(&mut stored, GuestAddress(0x3000)).unwrap();
        assert_eq!(stored, std::array::from_fn::<_, 64, _>(|index| index as u8));

        mem.write_slice(&old[..32], GuestAddress(0x3000)).unwrap();
        vcpu.jit_mem_log = Some(Vec::new());
        assert_eq!(unsafe { rax_jit_vec_store(&mut state, 0x3000, 31, 32) }, 1);
        let log = vcpu.jit_mem_log.take().unwrap();
        assert_eq!(log.len(), 4);
        for (index, &(addr, size, value)) in log.iter().enumerate() {
            assert_eq!(addr, 0x3000 + index as u64 * 8);
            assert_eq!(size, 8);
            assert_eq!(value, 0xCCCC_CCCC_CCCC_CCCC);
        }

        for (addr, size, expected_prefix) in [
            (0x3100, 4_u32, &[0, 1, 2, 3][..]),
            (0x3110, 8_u32, &[0, 1, 2, 3, 4, 5, 6, 7][..]),
        ] {
            mem.write_slice(&old[..8], GuestAddress(addr)).unwrap();
            vcpu.jit_mem_log = Some(Vec::new());
            assert_eq!(unsafe { rax_jit_vec_store(&mut state, addr, 31, size) }, 1);
            let mut scalar = [0u8; 8];
            mem.read_slice(&mut scalar, GuestAddress(addr)).unwrap();
            assert_eq!(&scalar[..size as usize], expected_prefix);
            assert_eq!(&scalar[size as usize..], &old[size as usize..8]);
            assert_eq!(
                vcpu.jit_mem_log.take().unwrap(),
                vec![(addr, size as u8, 0xCCCC_CCCC_CCCC_CCCC >> (64 - size * 8))]
            );
        }

        state.vector_scratch = [
            0x8877_6655_4433_2211,
            0xFFEE_DDCC_BBAA_0099,
            0x0123_4567_89AB_CDEF,
            0xFEDC_BA98_7654_3210,
            0,
            1,
            2,
            3,
        ];
        let architectural_before = state.zmm;
        mem.write_slice(&old[..8], GuestAddress(0x3120)).unwrap();
        assert_eq!(
            unsafe { rax_jit_vec_store(&mut state, 0x3120, X86_JIT_VECTOR_SCRATCH_INDEX, 8,) },
            1
        );
        let mut scratch_stored = [0u8; 8];
        mem.read_slice(&mut scratch_stored, GuestAddress(0x3120))
            .unwrap();
        assert_eq!(scratch_stored, 0x8877_6655_4433_2211u64.to_le_bytes());
        assert_eq!(
            state.zmm, architectural_before,
            "scratch store must not modify architectural vectors"
        );
        for (addr, size, expected_prefix) in [
            (0x3130, 1_u32, &[0x11][..]),
            (0x3140, 2_u32, &[0x11, 0x22][..]),
            (0x3150, 4_u32, &[0x11, 0x22, 0x33, 0x44][..]),
        ] {
            mem.write_slice(&old[..8], GuestAddress(addr)).unwrap();
            vcpu.jit_mem_log = Some(Vec::new());
            assert_eq!(
                unsafe { rax_jit_vec_store(&mut state, addr, X86_JIT_VECTOR_SCRATCH_INDEX, size,) },
                1
            );
            let mut scratch_scalar = [0u8; 8];
            mem.read_slice(&mut scratch_scalar, GuestAddress(addr))
                .unwrap();
            assert_eq!(&scratch_scalar[..size as usize], expected_prefix);
            assert_eq!(
                &scratch_scalar[size as usize..],
                &old[size as usize..8],
                "scratch store width must remain {size} bytes"
            );
            assert_eq!(
                vcpu.jit_mem_log.take().unwrap(),
                vec![(addr, size as u8, 0xCCCC_CCCC_CCCC_CCCC >> (64 - size * 8))]
            );
        }

        let end_before = [0x5Au8; 1];
        mem.write_slice(&end_before, GuestAddress(0xFFFF)).unwrap();
        assert_eq!(
            unsafe { rax_jit_vec_store(&mut state, 0xFFFF, X86_JIT_VECTOR_SCRATCH_INDEX, 2,) },
            0
        );
        let mut end_after = [0u8; 1];
        mem.read_slice(&mut end_after, GuestAddress(0xFFFF))
            .unwrap();
        assert_eq!(
            end_after, end_before,
            "faulting word store must not partially commit"
        );

        vcpu.mmu.mark_code_page(0x6000);
        let protected = [0x55u8; 16];
        mem.write_slice(&protected, GuestAddress(0x5FF8)).unwrap();
        assert_eq!(unsafe { rax_jit_vec_store(&mut state, 0x5FF8, 31, 16) }, 0);
        assert_eq!(
            unsafe { rax_jit_vec_store(&mut state, 0x5FF8, X86_JIT_VECTOR_SCRATCH_INDEX, 16,) },
            0
        );
        let mut unchanged = [0u8; 16];
        mem.read_slice(&mut unchanged, GuestAddress(0x5FF8))
            .unwrap();
        assert_eq!(unchanged, protected, "either covered code page must deopt");
        assert_eq!(
            unsafe {
                rax_jit_vec_store(
                    &mut state,
                    0x3000,
                    X86_JIT_VECTOR_MASKED_WORD_SCRATCH_LAST + 1,
                    16,
                )
            },
            0
        );
        assert_eq!(
            unsafe { rax_jit_vec_store(&mut state, 0x3000, X86_JIT_VECTOR_SCRATCH_INDEX, 3) },
            0
        );
        assert_eq!(unsafe { rax_jit_vec_store(&mut state, 0x3000, 0, 1) }, 0);
        assert_eq!(unsafe { rax_jit_vec_store(&mut state, 0x3000, 0, 2) }, 0);
        assert_eq!(
            unsafe { rax_jit_vec_load(std::ptr::null_mut(), 0, 0, 16, 0) },
            0
        );
        assert_eq!(
            unsafe { rax_jit_vec_store(std::ptr::null_mut(), 0, 0, 16) },
            0
        );
    }

    #[test]
    fn masked_word_scratch_store_is_sparse_fault_atomic_and_undoable() {
        let mem =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
        let mut vcpu = X86_64Vcpu::new(0, mem.clone());
        let mut state = GuestRegs::default();
        state.ctx = (&mut vcpu as *mut X86_64Vcpu) as u64;
        state.vector_scratch = [
            0x0706_0504_0302_0100,
            0x0F0E_0D0C_0B0A_0908,
            0x1716_1514_1312_1110,
            0x1F1E_1D1C_1B1A_1918,
            0,
            0,
            0,
            0,
        ];

        let old = [0xCC; 32];
        mem.write_slice(&old, GuestAddress(0x4000)).unwrap();
        state.k[3] = (1 << 0) | (1 << 2) | (1 << 7);
        vcpu.jit_mem_log = Some(Vec::new());
        assert_eq!(
            unsafe {
                rax_jit_vec_store(
                    &mut state,
                    0x4000,
                    X86_JIT_VECTOR_MASKED_WORD_SCRATCH_BASE + 3,
                    16,
                )
            },
            1
        );
        let mut stored = [0u8; 16];
        mem.read_slice(&mut stored, GuestAddress(0x4000)).unwrap();
        let expected = [
            0x00, 0x01, 0xCC, 0xCC, 0x04, 0x05, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
            0x0E, 0x0F,
        ];
        assert_eq!(stored, expected);
        assert_eq!(
            vcpu.jit_mem_log.take().unwrap(),
            vec![
                (0x4000, 2, 0xCCCC),
                (0x4004, 2, 0xCCCC),
                (0x400E, 2, 0xCCCC)
            ]
        );

        // An empty mask performs no address translation or memory access,
        // even when the nominal range wraps or is wholly unmapped.
        state.k[7] = 0;
        vcpu.jit_mem_log = Some(Vec::new());
        assert_eq!(
            unsafe {
                rax_jit_vec_store(
                    &mut state,
                    u64::MAX,
                    X86_JIT_VECTOR_MASKED_WORD_SCRATCH_BASE + 7,
                    32,
                )
            },
            1
        );
        assert_eq!(vcpu.jit_mem_log.take().unwrap(), Vec::new());

        // An inactive lane on a code page is not queried. Activating that lane
        // rejects the whole operation before any earlier active write.
        let protected = [0x5A; 8];
        mem.write_slice(&protected, GuestAddress(0x5FFC)).unwrap();
        vcpu.mmu.mark_code_page(0x6000);
        state.k[2] = 1 << 0;
        assert_eq!(
            unsafe {
                rax_jit_vec_store(
                    &mut state,
                    0x5FFC,
                    X86_JIT_VECTOR_MASKED_WORD_SCRATCH_BASE + 2,
                    8,
                )
            },
            1
        );
        let mut after_inactive = [0u8; 8];
        mem.read_slice(&mut after_inactive, GuestAddress(0x5FFC))
            .unwrap();
        assert_eq!(&after_inactive[..2], &[0x00, 0x01]);
        assert_eq!(&after_inactive[2..], &protected[2..]);

        mem.write_slice(&protected, GuestAddress(0x5FFC)).unwrap();
        state.k[2] = (1 << 0) | (1 << 2);
        assert_eq!(
            unsafe {
                rax_jit_vec_store(
                    &mut state,
                    0x5FFC,
                    X86_JIT_VECTOR_MASKED_WORD_SCRATCH_BASE + 2,
                    8,
                )
            },
            0
        );
        let mut after_active = [0u8; 8];
        mem.read_slice(&mut after_active, GuestAddress(0x5FFC))
            .unwrap();
        assert_eq!(after_active, protected);

        // Inactive lanes beyond mapped RAM are fully suppressed while an
        // earlier active lane commits normally.
        let sparse_boundary = [0xB7; 4];
        mem.write_slice(&sparse_boundary, GuestAddress(0xFFFC))
            .unwrap();
        state.k[1] = 1 << 0;
        assert_eq!(
            unsafe {
                rax_jit_vec_store(
                    &mut state,
                    0xFFFC,
                    X86_JIT_VECTOR_MASKED_WORD_SCRATCH_BASE + 1,
                    8,
                )
            },
            1
        );
        let mut sparse_boundary_after = [0u8; 4];
        mem.read_slice(&mut sparse_boundary_after, GuestAddress(0xFFFC))
            .unwrap();
        assert_eq!(sparse_boundary_after, [0x00, 0x01, 0xB7, 0xB7]);

        // The final active lane is unmapped. Plain-RAM validation must reject
        // it before committing the valid first active lane.
        let boundary = [0xA6; 6];
        mem.write_slice(&boundary, GuestAddress(0xFFFA)).unwrap();
        state.k[1] = (1 << 0) | (1 << 3);
        assert_eq!(
            unsafe {
                rax_jit_vec_store(
                    &mut state,
                    0xFFFA,
                    X86_JIT_VECTOR_MASKED_WORD_SCRATCH_BASE + 1,
                    8,
                )
            },
            0
        );
        let mut boundary_after = [0u8; 6];
        mem.read_slice(&mut boundary_after, GuestAddress(0xFFFA))
            .unwrap();
        assert_eq!(boundary_after, boundary);

        assert_eq!(
            unsafe {
                rax_jit_vec_store(
                    &mut state,
                    0x4000,
                    X86_JIT_VECTOR_MASKED_WORD_SCRATCH_BASE + 1,
                    24,
                )
            },
            0,
            "a transfer has a power of two bytes"
        );
    }

    #[test]
    fn masked_store_writes_the_selected_lanes_of_every_size() {
        let mem =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
        let mut vcpu = X86_64Vcpu::new(0, mem.clone());
        let mut state = GuestRegs::default();
        state.ctx = (&mut vcpu as *mut X86_64Vcpu) as u64;
        let source: Vec<u8> = (0..64).map(|byte| 0x80 | byte as u8).collect();
        for (word, chunk) in state.vector_scratch.iter_mut().zip(source.chunks_exact(8)) {
            *word = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        let mut store = |addr: u64, tag: u32, size: u32, mask: u64| {
            state.k = [!mask; 8];
            state.k[(tag % 8) as usize] = mask;
            // SAFETY: `state` and the CPU that it names outlive the call.
            unsafe { rax_jit_vec_store(&mut state, addr, tag, size) }
        };

        let masks = [0, 1, u64::MAX, 0x8000_0000_0000_0001, 0x5555_AAAA_00FF_F0F3];
        for (lane_log2, register) in (0..4u32).zip([1u32, 7, 3, 5]) {
            let lane = 1usize << lane_log2;
            let tag = X86_JIT_VECTOR_MASKED_SCRATCH_BASE + 8 * lane_log2 + register;
            for size in [8usize, 16, 32, 64] {
                for mask in masks {
                    // The range crosses a page.
                    let addr = 0x3000 - size as u64 / 2 - 1;
                    mem.write_slice(&[0x11; 66], GuestAddress(addr - 1))
                        .unwrap();
                    assert_eq!(store(addr, tag, size as u32, mask), 1);
                    let mut after = [0u8; 66];
                    mem.read_slice(&mut after, GuestAddress(addr - 1)).unwrap();
                    for (index, byte) in after.iter().enumerate() {
                        let selected = index
                            .checked_sub(1)
                            .filter(|offset| *offset < size && mask >> (offset / lane) & 1 != 0);
                        let expected = selected.map_or(0x11, |offset| source[offset]);
                        assert_eq!(
                            *byte, expected,
                            "lane={lane} size={size} mask={mask:#x} byte {index}"
                        );
                    }
                }
            }

            // The last lane lies outside RAM. It matters only when selected.
            let addr = 0x10000 - 16 + lane as u64;
            let last = 1u64 << (16 / lane - 1);
            mem.write_slice(&[0x22; 8], GuestAddress(addr)).unwrap();
            assert_eq!(store(addr, tag, 16, last | 1), 0, "lane={lane}");
            assert_eq!(mem.read_obj::<u8>(GuestAddress(addr)).unwrap(), 0x22);
            assert_eq!(store(addr, tag, 16, last - 1), 1, "lane={lane}");
            assert_eq!(mem.read_obj::<u8>(GuestAddress(addr)).unwrap(), 0x80);
        }

        // A compressed store writes the lowest lanes, as many as the mask
        // selects.
        for (lane_log2, register) in (0..4u32).zip([2u32, 6, 1, 7]) {
            let lane = 1usize << lane_log2;
            let tag = X86_JIT_VECTOR_COMPRESSED_SCRATCH_BASE + 8 * lane_log2 + register;
            for size in [16usize, 32, 64] {
                for mask in masks {
                    let selected = (0..size / lane).filter(|n| mask >> n & 1 != 0).count() * lane;
                    // The byte behind the selected lanes lies outside RAM.
                    let addr = 0x10000 - selected as u64;
                    mem.write_slice(&[0x11; 65], GuestAddress(0x10000 - 65))
                        .unwrap();
                    assert_eq!(store(addr, tag, size as u32, mask), 1);
                    let mut after = [0u8; 65];
                    mem.read_slice(&mut after, GuestAddress(0x10000 - 65))
                        .unwrap();
                    let (before, stored) = after.split_at(65 - selected);
                    let what = format!("lane={lane} size={size} mask={mask:#x}");
                    assert!(before.iter().all(|&byte| byte == 0x11), "{what}");
                    assert_eq!(stored, &source[..selected], "{what}");
                    if selected != 0 {
                        assert_eq!(store(addr + 1, tag, size as u32, mask), 0, "{what}");
                    }
                }
            }
        }

        // A checked store writes the selected lanes, but only if the complete
        // operand is RAM.
        for (lane_log2, register) in (0..4u32).zip([4u32, 1, 7, 2]) {
            let lane = 1usize << lane_log2;
            let tag = X86_JIT_VECTOR_CHECKED_SCRATCH_BASE + 8 * lane_log2 + register;
            for size in [16usize, 32, 64] {
                for mask in masks {
                    let what = format!("lane={lane} size={size} mask={mask:#x}");
                    let start = 0x10000 - size as u64;
                    mem.write_slice(&[0x11; 64], GuestAddress(0x10000 - 64))
                        .unwrap();
                    assert_eq!(store(start + 1, tag, size as u32, mask), 0, "{what}");
                    let mut after = [0u8; 64];
                    mem.read_slice(&mut after, GuestAddress(0x10000 - 64))
                        .unwrap();
                    assert_eq!(after, [0x11; 64], "{what}");

                    assert_eq!(store(start, tag, size as u32, mask), 1, "{what}");
                    let mut after = vec![0u8; size];
                    mem.read_slice(&mut after, GuestAddress(start)).unwrap();
                    for (index, &byte) in after.iter().enumerate() {
                        let is_selected = mask >> (index / lane) & 1 != 0;
                        let expected = if is_selected { source[index] } else { 0x11 };
                        assert_eq!(byte, expected, "{what}: byte {index}");
                    }
                }
            }
        }

        // K0 and tags behind the last lane size name no masked store, and a
        // lane does not exceed the transfer.
        for base in [
            X86_JIT_VECTOR_MASKED_SCRATCH_BASE,
            X86_JIT_VECTOR_COMPRESSED_SCRATCH_BASE,
            X86_JIT_VECTOR_CHECKED_SCRATCH_BASE,
        ] {
            for (tag, size) in [(base, 16), (base + 8, 16), (base + 25, 4)] {
                assert_eq!(store(0x4000, tag, size, u64::MAX), 0, "tag={tag}");
            }
        }
        let behind = X86_JIT_VECTOR_CHECKED_SCRATCH_BASE + 33;
        assert_eq!(store(0x4000, behind, 16, u64::MAX), 0);
    }

    /// Outside 64-bit mode, the lanes behind 4 GiB are at the start of the addresses,
    /// even if the program has a page at 4 GiB. The interpreter executes a store whose
    /// selected lanes follow each other across this boundary.
    #[test]
    fn masked_lanes_behind_4_gib_continue_at_address_0() {
        const OPERAND: u64 = 0xFFFF_FFF8;
        const FIRST_FRAME: u64 = 0xA000;
        const LAST_FRAME: u64 = 0xB000;
        const OTHER_FRAME: u64 = 0xC000;
        let mem =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
        // The pages at 0, at 4 GiB - 4 KiB and at 4 GiB.
        for (table, index, entry) in [
            (0x1000, 0, 0x2000),
            (0x2000, 0, 0x3000),
            (0x3000, 0, 0x4000),
            (0x4000, 0, FIRST_FRAME),
            (0x2000, 3, 0x5000),
            (0x5000, 511, 0x6000),
            (0x6000, 511, LAST_FRAME),
            (0x2000, 4, 0x7000),
            (0x7000, 0, 0x8000),
            (0x8000, 0, OTHER_FRAME),
        ] {
            let entry: u64 = entry | 3;
            mem.write_obj(entry, GuestAddress(table + 8 * index))
                .unwrap();
        }
        let mut vcpu = X86_64Vcpu::new(0, mem.clone());
        vcpu.sregs.cr0 = 0x8000_0001;
        vcpu.sregs.cr3 = 0x1000;
        vcpu.sregs.cr4 = 0x20;
        vcpu.sregs.efer = 0x500;
        assert!(!vcpu.sregs.cs.l);
        vcpu.mmu.flush_tlb();
        let mut state = GuestRegs::default();
        state.ctx = (&mut vcpu as *mut X86_64Vcpu) as u64;
        state.vector_scratch[..2].copy_from_slice(&[0x1716_1514_1312_1110, 0x1F1E_1D1C_1B1A_1918]);

        // Four lanes of 4 bytes. The linear address and the place of each.
        let lanes = [
            (0xFFFF_FFF8, LAST_FRAME + 0xFF8),
            (0xFFFF_FFFC, LAST_FRAME + 0xFFC),
            (0, FIRST_FRAME),
            (4, FIRST_FRAME + 4),
        ];
        let tag = X86_JIT_VECTOR_MASKED_SCRATCH_BASE + 8 * 2 + 1;
        for mask in 0..16u64 {
            for place in [LAST_FRAME + 0xFF8, FIRST_FRAME, OTHER_FRAME] {
                mem.write_slice(&[0x55; 8], GuestAddress(place)).unwrap();
            }
            state.k[1] = mask;
            vcpu.jit_mem_log = Some(Vec::new());
            // SAFETY: `state` and the CPU that it names outlive the call.
            let done = unsafe { rax_jit_vec_store(&mut state, OPERAND, tag, 16) };
            let is_native = mask & 0b0110 != 0b0110;
            assert_eq!(done, u64::from(is_native), "mask {mask:#x}");

            let is_stored = |lane: usize| is_native && mask >> lane & 1 != 0;
            let logged: Vec<_> = vcpu.jit_mem_log.take().unwrap();
            let logged: Vec<_> = logged.iter().map(|entry| entry.0).collect();
            let expected = (0..4).filter(|lane| is_stored(*lane));
            let expected: Vec<_> = expected.map(|lane| lanes[lane].0).collect();
            assert_eq!(logged, expected, "mask {mask:#x}");

            for (lane, (_, place)) in lanes.into_iter().enumerate() {
                let value: u32 = mem.read_obj(GuestAddress(place)).unwrap();
                let expected = if is_stored(lane) {
                    0x1312_1110 + 0x0404_0404 * lane as u32
                } else {
                    0x5555_5555
                };
                assert_eq!(value, expected, "mask {mask:#x}, lane {lane}");
            }
            let other: u64 = mem.read_obj(GuestAddress(OTHER_FRAME)).unwrap();
            assert_eq!(other, 0x5555_5555_5555_5555, "mask {mask:#x}");
        }
    }

    #[test]
    fn plain_ram_load_reports_other_memory_without_an_access() {
        let mem =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
        let mut vcpu = X86_64Vcpu::new(0, mem.clone());
        mem.write_slice(&[0x5A; 16], GuestAddress(0xFFF0)).unwrap();
        let mut state = GuestRegs::default();
        state.ctx = (&mut vcpu as *mut X86_64Vcpu) as u64;
        let mut load = |addr: u64, flags: u32| {
            state.vector_scratch = [u64::MAX; 8];
            // SAFETY: `state` and the CPU that it names outlive the call.
            let done = unsafe {
                rax_jit_vec_load(&mut state, addr, X86_JIT_VECTOR_SCRATCH_INDEX, 16, flags)
            };
            (done, state.vector_scratch)
        };

        let bytes = 0x5A5A_5A5A_5A5A_5A5A;
        let ones = u64::MAX;
        let kept = [bytes, bytes, ones, ones, ones, ones, ones, ones];
        assert_eq!(load(0xFFF0, X86_JIT_VECTOR_LOAD_PLAIN_RAM), (1, kept));
        assert_eq!(
            load(
                0xFFF0,
                X86_JIT_VECTOR_LOAD_PLAIN_RAM | X86_JIT_VECTOR_LOAD_CLEAR
            ),
            (1, [bytes, bytes, 0, 0, 0, 0, 0, 0])
        );
        // The last bytes lie outside RAM.
        assert_eq!(load(0xFFF8, X86_JIT_VECTOR_LOAD_PLAIN_RAM), (0, [ones; 8]));
    }
}
