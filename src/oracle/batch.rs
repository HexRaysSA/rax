//! Parallel stateless batch decoding and seeded oracle execution.
//!
//! Each item is decoded/lifted independently on a thread-local lifter/decoder
//! with zero shared mutable state, using `std::thread::scope` across up to
//! `threads` worker threads (defaulting to host `available_parallelism`) while
//! preserving exact input ordering.

use serde_json::Value;

use super::{OracleOptions, OracleSeed, decode_to_json, decode_to_json_with_seed};

/// One stateless decode/lift request for [`decode_batch_json`].
#[derive(Clone, Debug)]
pub struct BatchDecodeInput {
    pub bytes: Vec<u8>,
    pub options: OracleOptions,
}

impl BatchDecodeInput {
    pub fn new(bytes: impl Into<Vec<u8>>, options: OracleOptions) -> Self {
        Self {
            bytes: bytes.into(),
            options,
        }
    }
}

/// Resolve the effective worker count for a batch of `len` items.
/// `threads == 0` selects `std::thread::available_parallelism()`.
#[inline]
pub fn effective_worker_count(len: usize, threads: usize) -> usize {
    if len <= 1 {
        return 1;
    }
    let requested = if threads == 0 {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    } else {
        threads
    };
    requested.clamp(1, len)
}

/// Decode and optionally lift a batch of instructions to JSON in parallel,
/// preserving exact input ordering.
pub fn decode_batch_json(
    inputs: &[BatchDecodeInput],
    threads: usize,
) -> Vec<Result<Value, String>> {
    let workers = effective_worker_count(inputs.len(), threads);
    if workers <= 1 {
        return inputs
            .iter()
            .map(|item| decode_to_json(&item.bytes, &item.options))
            .collect();
    }

    let chunk_size = inputs.len().div_ceil(workers);
    let mut results: Vec<Result<Value, String>> = Vec::with_capacity(inputs.len());
    let mut slots: Vec<Option<Result<Value, String>>> = (0..inputs.len()).map(|_| None).collect();

    std::thread::scope(|scope| {
        for (in_chunk, out_chunk) in inputs
            .chunks(chunk_size)
            .zip(slots.chunks_mut(chunk_size))
        {
            scope.spawn(move || {
                for (item, slot) in in_chunk.iter().zip(out_chunk.iter_mut()) {
                    *slot = Some(decode_to_json(&item.bytes, &item.options));
                }
            });
        }
    });

    for slot in slots {
        results.push(slot.expect("batch worker populated every output slot"));
    }
    results
}

/// Decode, lift, and optionally execute a batch of seeded instructions in
/// parallel, preserving exact input ordering.
pub fn decode_batch_json_with_seed(
    inputs: &[(Vec<u8>, OracleOptions, Option<OracleSeed>)],
    threads: usize,
) -> Vec<Result<Value, String>> {
    let workers = effective_worker_count(inputs.len(), threads);
    if workers <= 1 {
        return inputs
            .iter()
            .map(|(bytes, opts, seed)| decode_to_json_with_seed(bytes, opts, seed.as_ref()))
            .collect();
    }

    let chunk_size = inputs.len().div_ceil(workers);
    let mut slots: Vec<Option<Result<Value, String>>> = (0..inputs.len()).map(|_| None).collect();

    std::thread::scope(|scope| {
        for (in_chunk, out_chunk) in inputs
            .chunks(chunk_size)
            .zip(slots.chunks_mut(chunk_size))
        {
            scope.spawn(move || {
                for ((bytes, opts, seed), slot) in in_chunk.iter().zip(out_chunk.iter_mut()) {
                    *slot = Some(decode_to_json_with_seed(bytes, opts, seed.as_ref()));
                }
            });
        }
    });

    slots
        .into_iter()
        .map(|slot| slot.expect("batch worker populated every output slot"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oracle::OracleIsa;

    #[test]
    fn parallel_batch_matches_sequential_order_across_isas() {
        let mut x86 = OracleOptions::default();
        x86.isa = OracleIsa::X86_64;
        let mut rv = OracleOptions::default();
        rv.isa = OracleIsa::RiscV;

        let inputs = vec![
            BatchDecodeInput::new(vec![0x90], x86),
            BatchDecodeInput::new(vec![0x48, 0x01, 0xD8], x86),
            BatchDecodeInput::new(vec![0x93, 0x00, 0x10, 0x00], rv),
            BatchDecodeInput::new(vec![0xC3], x86),
            BatchDecodeInput::new(vec![0x48, 0x31, 0xC0], x86),
            BatchDecodeInput::new(vec![0x13, 0x01, 0x01, 0xFF], rv),
        ];

        let seq = decode_batch_json(&inputs, 1);
        let par = decode_batch_json(&inputs, 4);
        assert_eq!(seq.len(), par.len());
        for (idx, (s, p)) in seq.iter().zip(par.iter()).enumerate() {
            assert_eq!(s, p, "batch mismatch at index {idx}");
        }
    }
}
