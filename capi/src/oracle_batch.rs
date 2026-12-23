//! Parallel batch static decode and analysis C API (`rax_decode_batch`,
//! `rax_analyze_batch`, ABI 1.20).
//!
//! Each item is completely stateless and independent, so callers can decode or
//! analyze thousands of instruction sites in parallel across host cores via
//! `std::thread::scope` with zero shared mutable state and exact input-order
//! preservation.

use std::os::raw::{c_int, c_void};
use std::slice;

use rax_engine::oracle::batch::effective_worker_count;

use crate::analyze::{RaxAnalysis, rax_analyze};
use crate::arch::RaxArch;
use crate::decode::{RaxDecoded, decode_slice};
use crate::guard;
use crate::status::RaxStatus;

/// One instruction input descriptor for [`rax_decode_batch`] and
/// [`rax_analyze_batch`]. Mirrors `rax_batch_item` in `rax.h`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RaxBatchItem {
    pub bytes: *const c_void,
    pub len: usize,
    pub pc: u64,
    pub arch: i32,
    pub mode: u32,
}

enum ValidatedItem<'a> {
    Ok {
        slice: &'a [u8],
        pc: u64,
        arch: RaxArch,
        raw_arch: c_int,
        mode: u32,
    },
    Err(RaxStatus),
}

fn validate_items<'a>(items: &'a [RaxBatchItem]) -> Vec<ValidatedItem<'a>> {
    items
        .iter()
        .map(|it| {
            if it.bytes.is_null() || it.len == 0 || it.len > isize::MAX as usize {
                return ValidatedItem::Err(RaxStatus::Arg);
            }
            let Some(arch) = RaxArch::from_i32(it.arch) else {
                return ValidatedItem::Err(RaxStatus::Arch);
            };

            // SAFETY: caller contract guarantees `it.bytes[..it.len]` is readable
            // and immutable for the duration of the batch call.
            let bytes = unsafe { slice::from_raw_parts(it.bytes.cast::<u8>(), it.len) };
            ValidatedItem::Ok {
                slice: bytes,
                pc: it.pc,
                arch,
                raw_arch: it.arch,
                mode: it.mode,
            }
        })
        .collect()
}

/// Decodes `count` independent instructions in parallel across up to `threads`
/// worker threads (`threads == 0` selects the host CPU count; `threads == 1`
/// runs inline on the calling thread).
///
/// Results are written into `out_decoded[0..count)` in exact input order.
/// If `out_statuses` is non-NULL, per-item status codes are written into
/// `out_statuses[0..count)`. Returns `RAX_OK` when the batch call itself is
/// well-formed (even if individual items had bad args/arch, which are reported
/// in `out_statuses` with zeroed `out_decoded[i]`).
#[unsafe(no_mangle)]
pub extern "C" fn rax_decode_batch(
    items: *const RaxBatchItem,
    count: usize,
    threads: u32,
    out_decoded: *mut RaxDecoded,
    out_statuses: *mut RaxStatus,
) -> RaxStatus {
    guard(|| {
        if count == 0 {
            return RaxStatus::Ok;
        }
        if items.is_null() || out_decoded.is_null() || count > isize::MAX as usize {
            return RaxStatus::Arg;
        }
        let item_slice = unsafe { slice::from_raw_parts(items, count) };
        let validated = validate_items(item_slice);
        let out_dec = unsafe { slice::from_raw_parts_mut(out_decoded, count) };
        let mut out_st = if out_statuses.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts_mut(out_statuses, count) })
        };

        let workers = effective_worker_count(threads as usize, count);
        let run_chunk = |vchunk: &[ValidatedItem<'_>],
                         dchunk: &mut [RaxDecoded],
                         mut schunk: Option<&mut [RaxStatus]>| {
            for (i, item) in vchunk.iter().enumerate() {
                match item {
                    // `rax_analyze` applies the same check after the mode.
                    ValidatedItem::Ok { arch, .. } if !arch.enabled() => {
                        dchunk[i] = RaxDecoded::zeroed();
                        if let Some(ref mut st) = schunk {
                            st[i] = RaxStatus::Unsupported;
                        }
                    }
                    ValidatedItem::Ok {
                        slice,
                        pc,
                        arch,
                        mode,
                        ..
                    } => {
                        dchunk[i] = decode_slice(*arch, *mode, *pc, slice);
                        if let Some(ref mut st) = schunk {
                            st[i] = RaxStatus::Ok;
                        }
                    }
                    ValidatedItem::Err(err) => {
                        dchunk[i] = RaxDecoded::zeroed();
                        if let Some(ref mut st) = schunk {
                            st[i] = *err;
                        }
                    }
                }
            }
        };

        if workers <= 1 {
            run_chunk(&validated, out_dec, out_st.as_deref_mut());
            return RaxStatus::Ok;
        }

        let chunk_size = count.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut v_rest = validated.as_slice();
            let mut d_rest = out_dec;
            let mut s_rest = out_st;
            while !v_rest.is_empty() {
                let take = chunk_size.min(v_rest.len());
                let (vc, vr) = v_rest.split_at(take);
                let (dc, dr) = d_rest.split_at_mut(take);
                let sc = match s_rest.take() {
                    Some(sr) => {
                        let (c, r) = sr.split_at_mut(take);
                        s_rest = Some(r);
                        Some(c)
                    }
                    None => None,
                };
                v_rest = vr;
                d_rest = dr;
                scope.spawn(move || {
                    run_chunk(vc, dc, sc);
                });
            }
        });
        RaxStatus::Ok
    })
}

/// Analyzes `count` independent instruction summaries in parallel across up to
/// `threads` worker threads (`threads == 0` selects the host CPU count).
///
/// Populates each `out_analyses[i]` with summary metadata (`decoded`, `flags`,
/// `flags_read`/`written`/`undefined`, `smir_op_count`, and
/// `required_effect_count`, with `effect_count == 0`). Per-item statuses are
/// stored in `out_statuses[i]` if non-NULL.
#[unsafe(no_mangle)]
pub extern "C" fn rax_analyze_batch(
    items: *const RaxBatchItem,
    count: usize,
    threads: u32,
    out_analyses: *mut RaxAnalysis,
    out_statuses: *mut RaxStatus,
) -> RaxStatus {
    guard(|| {
        if count == 0 {
            return RaxStatus::Ok;
        }
        if items.is_null() || out_analyses.is_null() || count > isize::MAX as usize {
            return RaxStatus::Arg;
        }
        let item_slice = unsafe { slice::from_raw_parts(items, count) };
        let validated = validate_items(item_slice);
        let out_an = unsafe { slice::from_raw_parts_mut(out_analyses, count) };
        let mut out_st = if out_statuses.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts_mut(out_statuses, count) })
        };

        let workers = effective_worker_count(threads as usize, count);
        let run_chunk = |vchunk: &[ValidatedItem<'_>],
                         achunk: &mut [RaxAnalysis],
                         mut schunk: Option<&mut [RaxStatus]>| {
            for (i, item) in vchunk.iter().enumerate() {
                match item {
                    ValidatedItem::Ok {
                        slice,
                        pc,
                        raw_arch,
                        mode,
                        ..
                    } => {
                        let mut summary = RaxAnalysis::zeroed();
                        let mut eff_count = 0usize;
                        let st = rax_analyze(
                            *raw_arch,
                            *mode,
                            *pc,
                            slice.as_ptr() as *const c_void,
                            slice.len(),
                            &mut summary,
                            std::ptr::null_mut(),
                            0,
                            &mut eff_count,
                        );
                        achunk[i] = summary;
                        if let Some(ref mut s) = schunk {
                            s[i] = st;
                        }
                    }
                    ValidatedItem::Err(err) => {
                        achunk[i] = RaxAnalysis::zeroed();
                        if let Some(ref mut s) = schunk {
                            s[i] = *err;
                        }
                    }
                }
            }
        };

        if workers <= 1 {
            run_chunk(&validated, out_an, out_st.as_deref_mut());
            return RaxStatus::Ok;
        }

        let chunk_size = count.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut v_rest = validated.as_slice();
            let mut a_rest = out_an;
            let mut s_rest = out_st;
            while !v_rest.is_empty() {
                let take = chunk_size.min(v_rest.len());
                let (vc, vr) = v_rest.split_at(take);
                let (ac, ar) = a_rest.split_at_mut(take);
                let sc = match s_rest.take() {
                    Some(sr) => {
                        let (c, r) = sr.split_at_mut(take);
                        s_rest = Some(r);
                        Some(c)
                    }
                    None => None,
                };
                v_rest = vr;
                a_rest = ar;
                scope.spawn(move || {
                    run_chunk(vc, ac, sc);
                });
            }
        });
        RaxStatus::Ok
    })
}

#[cfg(all(
    test,
    feature = "guest-x86_64",
    feature = "guest-arm",
    feature = "guest-riscv"
))]
mod tests {
    use super::*;
    use crate::analyze::{RAX_ANALYSIS_HAS_SMIR, RAX_ANALYSIS_VALID};
    use crate::arch::RAX_MODE_64;
    use crate::decode::RAX_FLOW_RETURN;

    #[test]
    fn parallel_decode_and_analyze_batch_matches_single_threaded() {
        let samples: &[(&[u8], i32, u32)] = &[
            (&[0x48, 0x01, 0xd8], RaxArch::X86 as i32, RAX_MODE_64), // add rax, rbx
            (&[0xc3], RaxArch::X86 as i32, RAX_MODE_64),             // ret
            (&[0x00, 0x00, 0x01, 0x8b], RaxArch::Arm64 as i32, 0),   // add x0, x0, x1
            (&[0x33, 0x05, 0xc5, 0x00], RaxArch::Riscv64 as i32, 0), // add a0, a0, a2
        ];
        let mut items = Vec::new();
        for i in 0..64usize {
            let (bytes, arch, mode) = samples[i % samples.len()];
            items.push(RaxBatchItem {
                bytes: bytes.as_ptr() as *const c_void,
                len: bytes.len(),
                pc: 0x1000 + (i as u64) * 4,
                arch,
                mode,
            });
        }

        let mut dec_seq = vec![RaxDecoded::zeroed(); items.len()];
        let mut dec_par = vec![RaxDecoded::zeroed(); items.len()];
        let mut st_par = vec![RaxStatus::Internal; items.len()];

        assert_eq!(
            rax_decode_batch(
                items.as_ptr(),
                items.len(),
                1,
                dec_seq.as_mut_ptr(),
                std::ptr::null_mut()
            ),
            RaxStatus::Ok
        );
        assert_eq!(
            rax_decode_batch(
                items.as_ptr(),
                items.len(),
                4,
                dec_par.as_mut_ptr(),
                st_par.as_mut_ptr()
            ),
            RaxStatus::Ok
        );
        for i in 0..items.len() {
            assert_eq!(st_par[i], RaxStatus::Ok);
            assert_eq!(dec_seq[i].valid, dec_par[i].valid);
            assert_eq!(dec_seq[i].size, dec_par[i].size);
            assert_eq!(dec_seq[i].flow, dec_par[i].flow);
            assert_eq!(dec_seq[i].valid, 1);
            if i % samples.len() == 1 {
                assert_eq!(dec_par[i].flow, RAX_FLOW_RETURN);
            }
        }

        let mut an_seq = vec![RaxAnalysis::zeroed(); items.len()];
        let mut an_par = vec![RaxAnalysis::zeroed(); items.len()];
        let mut an_st = vec![RaxStatus::Internal; items.len()];
        assert_eq!(
            rax_analyze_batch(
                items.as_ptr(),
                items.len(),
                1,
                an_seq.as_mut_ptr(),
                std::ptr::null_mut()
            ),
            RaxStatus::Ok
        );
        assert_eq!(
            rax_analyze_batch(
                items.as_ptr(),
                items.len(),
                4,
                an_par.as_mut_ptr(),
                an_st.as_mut_ptr()
            ),
            RaxStatus::Ok
        );
        for i in 0..items.len() {
            assert_eq!(an_st[i], RaxStatus::Ok);
            assert_ne!(an_par[i].flags & RAX_ANALYSIS_VALID, 0);
            assert_ne!(an_par[i].flags & RAX_ANALYSIS_HAS_SMIR, 0);
            assert_eq!(an_seq[i].flags, an_par[i].flags);
            assert_eq!(
                an_seq[i].required_effect_count,
                an_par[i].required_effect_count
            );
            assert_eq!(an_seq[i].smir_op_count, an_par[i].smir_op_count);
        }
    }
}
