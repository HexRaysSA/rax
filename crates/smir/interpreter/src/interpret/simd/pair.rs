//! AArch64 SIMD&FP register pairs (`LDP`/`STP` of S, D, and Q registers).

use super::*;

/// Bytes of the widest pair: two Q registers.
const MAX_PAIR_BYTES: usize = 32;

/// Bytes of one register, or `None` for a width without a pair encoding.
fn register_bytes(width: MemWidth) -> Option<usize> {
    match width {
        MemWidth::B4 | MemWidth::B8 | MemWidth::B16 => Some(width.bytes() as usize),
        _ => None,
    }
}

impl SmirInterpreter {
    /// Whether a `LoadPair` or `StorePair` names two AArch64 V registers.
    pub(crate) fn is_arm_vector_pair(first: VReg, second: VReg) -> bool {
        matches!(
            (first, second),
            (
                VReg::Arch(ArchReg::Arm(ArmReg::V(_))),
                VReg::Arch(ArchReg::Arm(ArmReg::V(_)))
            )
        )
    }

    /// Reads both registers before it writes either, so a fault in the second
    /// half leaves both destinations unchanged. Each destination is
    /// zero-extended to 128 bits.
    pub(crate) fn load_vector_pair(
        ctx: &mut SmirContext,
        memory: &mut dyn SmirMemory,
        address: u64,
        destinations: [VReg; 2],
        width: MemWidth,
    ) -> Result<(), MemoryError> {
        let Some(size) = register_bytes(width) else {
            ctx.request_exit(ExitReason::Unsupported {
                addr: ctx.pc,
                operation: "AArch64 vector pair load width",
            });
            return Ok(());
        };
        let mut bytes = [0; MAX_PAIR_BYTES];
        memory.read(address, &mut bytes[..2 * size])?;
        for (destination, half) in destinations.into_iter().zip(bytes.chunks_exact(size)) {
            let mut register = [0; 16];
            register[..size].copy_from_slice(half);
            let bits = u128::from_le_bytes(register);
            let mut value: VecValue = [0; 16];
            value[0] = bits as u64;
            value[1] = (bits >> 64) as u64;
            Self::write_vec(ctx, destination, value);
        }
        Ok(())
    }

    /// Checks both halves before it writes either one.
    pub(crate) fn store_vector_pair(
        ctx: &mut SmirContext,
        memory: &mut dyn SmirMemory,
        address: u64,
        sources: [VReg; 2],
        width: MemWidth,
    ) -> Result<(), MemoryError> {
        let Some(size) = register_bytes(width) else {
            ctx.request_exit(ExitReason::Unsupported {
                addr: ctx.pc,
                operation: "AArch64 vector pair store width",
            });
            return Ok(());
        };
        let mut bytes = [0; MAX_PAIR_BYTES];
        for (source, half) in sources.into_iter().zip(bytes.chunks_exact_mut(size)) {
            let value = Self::read_vec(ctx, source);
            let bits = u128::from(value[0]) | (u128::from(value[1]) << 64);
            half.copy_from_slice(&bits.to_le_bytes()[..size]);
        }
        memory.probe_write(address, 2 * size)?;
        memory.write(address, &bytes[..2 * size])
    }
}
