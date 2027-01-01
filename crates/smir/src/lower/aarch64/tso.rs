//! Code generation for the memory ordering strategy selected by the host.

use super::Aarch64Lowerer;

/// Concrete codegen strategy resolved for one host worker thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResolvedTsoStrategy {
    /// Apple Silicon per-thread hardware TSO verified active on this thread.
    HardwareAppleTso,
    /// ARMv8.3 `FEAT_LRCPC`: emit `LDAPR` (or `LDR`+`DMB ISHLD` for helper/wide
    /// paths) for guest loads and `STLR` (or `DMB ISHST`+`STR`) for stores.
    SoftwareLrcpc,
    /// ARMv8.0 baseline: emit `LDR` + `DMB ISHLD` and `DMB ISHST` + `STR`.
    SoftwareDmb,
    /// No TSO barriers emitted (single-threaded / `--tso-policy relaxed`).
    #[default]
    Relaxed,
}

/// ARM64 `DMB ISHLD` (Inner Shareable Load-Load / Load-Store barrier).
pub const A64_DMB_ISHLD: u32 = 0xd503_39bf;
/// ARM64 `DMB ISHST` (Inner Shareable Store-Store barrier).
pub const A64_DMB_ISHST: u32 = 0xd503_3abf;
/// ARM64 `DMB ISH` (Inner Shareable full barrier, enforces Load-Store + Store-Store).
pub const A64_DMB_ISH: u32 = 0xd503_3bbf;

impl Aarch64Lowerer {
    /// Configure cross-ISA TSO enforcement strategy for x86-64 guest lowering.
    pub fn set_tso_strategy(&mut self, strategy: ResolvedTsoStrategy) {
        self.tso_strategy = strategy;
    }

    /// Current cross-ISA TSO enforcement strategy.
    #[inline]
    pub fn tso_strategy(&self) -> ResolvedTsoStrategy {
        self.tso_strategy
    }

    /// Encode ARMv8.3 `LDAPR{B,H,}` (`size` = 0..=3 for 1/2/4/8 bytes):
    /// `size[31:30] | 111000 | 101 | 11111 | 1100 | 00 | Rn[9:5] | Rt[4:0]`.
    #[inline]
    pub(super) fn emit_ldapr(&mut self, rt: u8, rn: u8, size: u32) {
        let word = ((size & 3) << 30)
            | 0x38bf_c000
            | ((u32::from(rn) & 0x1f) << 5)
            | (u32::from(rt) & 0x1f);
        self.emit(word);
    }

    /// Emit the post-load TSO ordering barrier (when software TSO is active on
    /// a regular load path that could not be fused into `LDAPR`).
    #[inline]
    pub(super) fn emit_tso_after_load(&mut self) {
        if matches!(
            self.tso_strategy,
            ResolvedTsoStrategy::SoftwareLrcpc | ResolvedTsoStrategy::SoftwareDmb
        ) {
            // Prevents later loads AND later stores from passing this load
            // (x86 TSO forbids both Load->Load and Load->Store reordering).
            self.emit(A64_DMB_ISHLD);
        }
    }

    /// Emit the pre-store TSO ordering barrier (prevents prior loads and prior
    /// stores from passing this store).
    #[inline]
    pub(super) fn emit_tso_before_store(&mut self) {
        if matches!(
            self.tso_strategy,
            ResolvedTsoStrategy::SoftwareLrcpc | ResolvedTsoStrategy::SoftwareDmb
        ) {
            // Note: DMB ISHST orders Store->Store only; x86 TSO also forbids
            // Load->Store reordering (already covered by DMB ISHLD after loads,
            // so emitting DMB ISHST before stores completes the TSO matrix:
            // L->L (ISHLD), L->S (ISHLD), S->S (ISHST), while S->L remains
            // relaxed just like x86 hardware!).
            self.emit(A64_DMB_ISHST);
        }
    }
}

#[cfg(test)]
mod tests {
    use rax_core::extensions::aarch64 as extensions;

    use super::*;
    use crate::lower::SmirLowerer;

    #[test]
    fn ldapr_encodings_match_armv8_3_specification() {
        let mut lowerer = extensions::with_all(Aarch64Lowerer::new);
        lowerer.emit_ldapr(0, 1, 0); // ldaprb w0, [x1] -> 0x38bfc020
        lowerer.emit_ldapr(0, 1, 1); // ldaprh w0, [x1] -> 0x78bfc020
        lowerer.emit_ldapr(0, 1, 2); // ldapr  w0, [x1] -> 0xb8bfc020
        lowerer.emit_ldapr(0, 1, 3); // ldapr  x0, [x1] -> 0xf8bfc020
        let code = lowerer.finalize().unwrap();
        let words: Vec<u32> = code
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            words,
            vec![0x38bf_c020, 0x78bf_c020, 0xb8bf_c020, 0xf8bf_c020]
        );
    }
}
